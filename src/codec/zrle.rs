use crate::{PixelFormat, Rect, VncError, VncEvent};
use std::future::Future;
use tokio::io::{AsyncRead, AsyncReadExt};

const TILE: usize = 64;
const MAX_PALETTE: usize = 127;
/// Rectangles compressed to more than this are decoded off the async threads.
#[cfg(not(target_arch = "wasm32"))]
const BLOCKING_FROM: usize = 16 * 1024;
/// How much the inflated buffer grows at a time.
const INFLATE_STEP: usize = 256 * 1024;

/// How a pixel is stored in the stream and in the decoded image.
#[derive(Clone, Copy)]
struct Layout {
    /// Bytes of a pixel in the image.
    pixel: usize,
    /// Bytes of a pixel in the stream (CPIXEL).
    packed: usize,
    /// Whether the byte left out of the stream is the first one.
    pads_first: bool,
}

impl Layout {
    fn new(format: &PixelFormat) -> Self {
        let pixel = format.bits_per_pixel as usize / 8;
        let whole = Self {
            pixel,
            packed: pixel,
            pads_first: false,
        };
        if format.bits_per_pixel != 32 || format.true_color_flag == 0 || format.depth > 24 {
            return whole;
        }
        let mask = ((format.red_max as u32) << format.red_shift)
            | ((format.green_max as u32) << format.green_shift)
            | ((format.blue_max as u32) << format.blue_shift);
        let is_big_endian = format.big_endian_flag > 0;
        let pads_first = if mask & 0x0000_00ff == 0 {
            !is_big_endian
        } else if mask & 0xff00_0000 == 0 {
            is_big_endian
        } else {
            return whole;
        };
        Self {
            pixel,
            packed: 3,
            pads_first,
        }
    }
}

/// Reads the inflated bytes of one rectangle.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], VncError> {
        let (taken, left) = self
            .0
            .split_at_checked(length)
            .ok_or(VncError::InvalidImageData)?;
        self.0 = left;
        Ok(taken)
    }

    fn byte(&mut self) -> Result<u8, VncError> {
        let (first, left) = self.0.split_first().ok_or(VncError::InvalidImageData)?;
        self.0 = left;
        Ok(*first)
    }

    fn pixel<const N: usize>(&mut self, layout: Layout) -> Result<[u8; N], VncError> {
        Ok(unpack(self.take(layout.packed)?, layout.pads_first))
    }

    fn run_length(&mut self, limit: usize) -> Result<usize, VncError> {
        let mut length = 1;
        loop {
            let part = self.byte()?;
            length += usize::from(part);
            if length > limit {
                return Err(VncError::InvalidImageData);
            }
            if part != 255 {
                return Ok(length);
            }
        }
    }
}

/// Fills the byte left out of the stream with 255.
#[inline(always)]
fn unpack<const N: usize>(packed: &[u8], pads_first: bool) -> [u8; N] {
    let mut pixel = [255; N];
    let start = usize::from(pads_first);
    for (to, from) in pixel[start..].iter_mut().zip(packed) {
        *to = *from;
    }
    pixel
}

/// Decodes one tile into `tile`, whose pixels are in reading order.
fn decode_tile<const N: usize>(
    reader: &mut Reader<'_>,
    layout: Layout,
    width: usize,
    tile: &mut [[u8; N]],
) -> Result<(), VncError> {
    let control = reader.byte()?;
    let is_rle = control & 0x80 > 0;
    let palette_size = usize::from(control & 0x7f);
    if matches!((is_rle, palette_size), (false, 17..) | (true, 1)) {
        tracing::error!("ZRLE subencoding error {control}");
        return Err(VncError::InvalidImageData);
    }
    let mut palette = [[255; N]; MAX_PALETTE];
    for color in &mut palette[..palette_size] {
        *color = reader.pixel(layout)?;
    }
    let palette = &palette[..palette_size];
    let color = |index: usize| palette.get(index).ok_or(VncError::InvalidImageData);
    match (is_rle, palette_size) {
        (false, 0) => {
            let packed = reader.take(tile.len() * layout.packed)?;
            if (N, layout.packed, layout.pads_first) == (4, 3, false) {
                // The usual format: constant sizes let the compiler use wide moves.
                for (to, from) in tile.iter_mut().zip(packed.as_chunks::<3>().0) {
                    *to = unpack(from, false);
                }
            } else {
                for (to, from) in tile.iter_mut().zip(packed.chunks_exact(layout.packed)) {
                    *to = unpack(from, layout.pads_first);
                }
            }
        }
        (false, 1) => tile.fill(palette[0]),
        (false, _) => {
            let bits = match palette_size {
                2 => 1,
                3..=4 => 2,
                _ => 4,
            };
            let mask = (1 << bits) - 1;
            for row in tile.chunks_exact_mut(width) {
                // Every row starts at a new byte.
                let packed = reader.take((width * bits).div_ceil(8))?;
                for (pixels, byte) in row.chunks_mut(8 / bits).zip(packed) {
                    let mut shift = 8;
                    for pixel in pixels {
                        shift -= bits;
                        *pixel = *color(usize::from(byte >> shift) & mask)?;
                    }
                }
            }
        }
        (true, 0) => {
            let mut left = tile;
            while !left.is_empty() {
                let pixel = reader.pixel(layout)?;
                let length = reader.run_length(left.len())?;
                let (run, rest) = left.split_at_mut(length);
                run.fill(pixel);
                left = rest;
            }
        }
        (true, _) => {
            let mut left = tile;
            while !left.is_empty() {
                let control = reader.byte()?;
                let pixel = *color(usize::from(control & 0x7f))?;
                let length = if control & 0x80 > 0 {
                    reader.run_length(left.len())?
                } else {
                    1
                };
                let (run, rest) = left.split_at_mut(length);
                run.fill(pixel);
                left = rest;
            }
        }
    }
    Ok(())
}

fn decode_tiles<const N: usize>(
    inflated: &[u8],
    layout: Layout,
    (width, height): (usize, usize),
) -> Result<Vec<u8>, VncError> {
    let mut image = super::initialized_vec(width * height * N);
    let mut reader = Reader(inflated);
    let mut tile = [[0; N]; TILE * TILE];
    for band in image.chunks_mut(width * TILE * N) {
        let rows = band.len() / (width * N);
        for x in (0..width).step_by(TILE) {
            let columns = TILE.min(width - x);
            let tile = &mut tile[..columns * rows];
            decode_tile(&mut reader, layout, columns, tile)?;
            for (line, row) in band
                .chunks_exact_mut(width * N)
                .zip(tile.chunks_exact(columns))
            {
                line[x * N..(x + columns) * N].copy_from_slice(row.as_flattened());
            }
        }
    }
    Ok(image)
}

/// The zlib stream runs through all rectangles of a connection.
struct Inflater {
    zlib: flate2::Decompress,
    /// Reused between rectangles.
    inflated: Vec<u8>,
}

impl Inflater {
    fn inflate(&mut self, mut input: &[u8], limit: usize) -> Result<(), VncError> {
        self.inflated.clear();
        loop {
            if self.inflated.len() == self.inflated.capacity() {
                if self.inflated.len() > limit {
                    return Err(VncError::InvalidImageData);
                }
                self.inflated.reserve(INFLATE_STEP);
            }
            let (read, written) = (self.zlib.total_in(), self.inflated.len());
            let status = self
                .zlib
                .decompress_vec(input, &mut self.inflated, flate2::FlushDecompress::None)
                .map_err(|_| VncError::InvalidImageData)?;
            let read = (self.zlib.total_in() - read) as usize;
            input = input.get(read..).ok_or(VncError::InvalidImageData)?;
            if status == flate2::Status::StreamEnd {
                return Err(VncError::InvalidImageData);
            }
            let has_room = self.inflated.len() < self.inflated.capacity();
            if has_room && input.is_empty() {
                return Ok(());
            }
            if has_room && read == 0 && self.inflated.len() == written {
                return Err(VncError::InvalidImageData);
            }
        }
    }

    fn decode(
        &mut self,
        input: &[u8],
        layout: Layout,
        (width, height): (usize, usize),
    ) -> Result<Vec<u8>, VncError> {
        let tiles = width.div_ceil(TILE) * height.div_ceil(TILE);
        // The longest valid data: runs of one pixel, and a full palette in every tile.
        let limit =
            width * height * (layout.packed + 1) + tiles * (1 + MAX_PALETTE * layout.packed);
        self.inflate(input, limit)?;
        match layout.pixel {
            1 => decode_tiles::<1>(&self.inflated, layout, (width, height)),
            2 => decode_tiles::<2>(&self.inflated, layout, (width, height)),
            4 => decode_tiles::<4>(&self.inflated, layout, (width, height)),
            _ => Err(VncError::InvalidImageData),
        }
    }
}

pub struct Decoder {
    /// Gone once the stream is broken.
    inflater: Option<Inflater>,
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            inflater: Some(Inflater {
                zlib: flate2::Decompress::new(true),
                inflated: Vec::new(),
            }),
        }
    }

    /// Decodes a rectangle and reports it as one image.
    pub async fn decode<S, F, Fut>(
        &mut self,
        format: &PixelFormat,
        rect: &Rect,
        input: &mut S,
        output_func: &F,
    ) -> Result<(), VncError>
    where
        S: AsyncRead + Unpin,
        F: Fn(VncEvent) -> Fut,
        Fut: Future<Output = Result<(), VncError>>,
    {
        crate::limits::dimensions(rect.width, rect.height)?;
        format.validate()?;
        let length = input.read_u32().await? as usize;
        if length > crate::limits::MAX_COMPRESSED {
            return Err(VncError::InvalidImageData);
        }
        let mut data = super::initialized_vec(length);
        input.read_exact(&mut data).await?;

        let layout = Layout::new(format);
        let size = (usize::from(rect.width), usize::from(rect.height));
        let mut inflater = self.inflater.take().ok_or(VncError::InvalidImageData)?;
        let decode = move || {
            let image = inflater.decode(&data, layout, size);
            (image, inflater)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (image, inflater) = if length > BLOCKING_FROM {
            tokio::task::spawn_blocking(decode)
                .await
                .map_err(|_| VncError::InvalidImageData)?
        } else {
            decode()
        };
        #[cfg(target_arch = "wasm32")]
        let (image, inflater) = decode();
        let image = image?;
        self.inflater = Some(inflater);
        output_func(VncEvent::RawImage(*rect, image)).await
    }
}

#[cfg(test)]
mod tests;

use super::*;
use std::sync::Mutex;

fn compress(compressor: &mut flate2::Compress, data: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(1024);
    compressor
        .compress_vec(data, &mut output, flate2::FlushCompress::Sync)
        .unwrap();
    let mut packet = (output.len() as u32).to_be_bytes().to_vec();
    packet.extend(output);
    packet
}

#[tokio::test]
async fn malformed_palette_index_and_runs_return_errors() {
    // 1x1 tiles: packed index 3 into a three-color palette; overlong plain/indexed
    // runs; index 2 into a two-color palette; illegal subencoding; truncated pixel.
    for data in [
        vec![3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0xc0],
        vec![128, 1, 2, 3, 1],
        vec![130, 1, 2, 3, 4, 5, 6, 128, 1],
        vec![130, 1, 2, 3, 4, 5, 6, 2],
        vec![129, 1, 2, 3],
        vec![0, 1],
    ] {
        let mut compressor = flate2::Compress::new(flate2::Compression::fast(), true);
        let packet = compress(&mut compressor, &data);
        let mut input = packet.as_slice();
        let result = Decoder::new()
            .decode(
                &PixelFormat::rgba(),
                &Rect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                },
                &mut input,
                &|_| async { Ok(()) },
            )
            .await;
        assert!(result.is_err(), "malformed input accepted: {data:?}");
    }
}

#[tokio::test]
async fn valid_modes_and_persistent_compression_preserve_pixels() {
    let mut compressor = flate2::Compress::new(flate2::Compression::fast(), true);
    let mut decoder = Decoder::new();
    // Raw, solid, packed-palette, plain RLE and palette RLE for a two-pixel tile.
    for (data, expected) in [
        (vec![0, 1, 2, 3, 4, 5, 6], vec![1, 2, 3, 255, 4, 5, 6, 255]),
        (vec![1, 1, 2, 3], vec![1, 2, 3, 255, 1, 2, 3, 255]),
        (
            vec![2, 1, 2, 3, 4, 5, 6, 0x40],
            vec![1, 2, 3, 255, 4, 5, 6, 255],
        ),
        (vec![128, 1, 2, 3, 1], vec![1, 2, 3, 255, 1, 2, 3, 255]),
        (
            vec![130, 1, 2, 3, 4, 5, 6, 128, 1],
            vec![1, 2, 3, 255, 1, 2, 3, 255],
        ),
    ] {
        let packet = compress(&mut compressor, &data);
        let mut input = packet.as_slice();
        let output = Mutex::new(Vec::new());
        decoder
            .decode(
                &PixelFormat::rgba(),
                &Rect {
                    x: 0,
                    y: 0,
                    width: 2,
                    height: 1,
                },
                &mut input,
                &|event| {
                    output.lock().unwrap().push(event);
                    async { Ok(()) }
                },
            )
            .await
            .unwrap();
        let VncEvent::RawImage(_, pixels) = output.into_inner().unwrap().remove(0) else {
            panic!("expected pixels");
        };
        assert_eq!(pixels, expected);
    }
}

/// Every kind of tile, in rectangles whose edges do not fall on tiles, matches the pixels it was made from.
#[tokio::test]
async fn every_tile_kind_restores_its_pixels() {
    let mut seed = 7_u32;
    let mut random = move |below: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % below
    };
    let mut compressor = flate2::Compress::new(flate2::Compression::fast(), true);
    let mut decoder = Decoder::new();
    for (width, height) in [(1, 1), (63, 65), (200, 130), (130, 7), (256, 128)] {
        let mut data = Vec::new();
        let mut expected = vec![[0_u8; 4]; width * height];
        for top in (0..height).step_by(64) {
            for left in (0..width).step_by(64) {
                let (columns, rows) = (64.min(width - left), 64.min(height - top));
                let colors = [0, 1, 2, 3, 4, 5, 16, 127][random(8)];
                let is_rle = colors != 1 && (colors > 16 || random(2) == 0);
                let palette: Vec<[u8; 3]> = (0..colors)
                    .map(|n| [n as u8, random(256) as u8, 9])
                    .collect();
                data.push(colors as u8 | u8::from(is_rle) << 7);
                data.extend(palette.as_flattened());
                // Runs go through row ends, and some are longer than one length byte.
                let mut cells = Vec::new();
                while cells.len() < columns * rows {
                    let run = [1, 1, 3, 255, 256, 700][random(6)].min(columns * rows - cells.len());
                    let index = random(colors.max(1));
                    let color = palette.get(index).copied().unwrap_or([
                        random(256) as u8,
                        random(256) as u8,
                        1,
                    ]);
                    if is_rle {
                        if colors == 0 {
                            data.extend(color);
                        } else {
                            data.push(index as u8 | u8::from(run > 1) << 7);
                        }
                        if colors == 0 || run > 1 {
                            data.extend(std::iter::repeat_n(255, (run - 1) / 255));
                            data.push(((run - 1) % 255) as u8);
                        }
                    }
                    cells.extend(std::iter::repeat_n((index, color), run));
                }
                if !is_rle && colors == 0 {
                    data.extend(cells.iter().flat_map(|(_, color)| *color));
                } else if !is_rle && colors > 1 {
                    let bits = [1, 2, 4][usize::from(colors > 2) + usize::from(colors > 4)];
                    for row in cells.chunks(columns) {
                        for part in row.chunks(8 / bits) {
                            let byte = part.iter().enumerate().fold(0, |byte, (at, (index, _))| {
                                byte | index << (8 - bits * (at + 1))
                            });
                            data.push(byte as u8);
                        }
                    }
                }
                for (at, (_, [r, g, b])) in cells.into_iter().enumerate() {
                    expected[(top + at / columns) * width + left + at % columns] = [r, g, b, 255];
                }
            }
        }
        let mut output = Vec::with_capacity(data.len() * 2 + 1024);
        compressor
            .compress_vec(&data, &mut output, flate2::FlushCompress::Sync)
            .unwrap();
        let packet = [&(output.len() as u32).to_be_bytes()[..], &output].concat();
        let rect = Rect {
            x: 5,
            y: 6,
            width: width as u16,
            height: height as u16,
        };
        let images = Mutex::new(Vec::new());
        decoder
            .decode(
                &PixelFormat::rgba(),
                &rect,
                &mut packet.as_slice(),
                &|event| {
                    images.lock().unwrap().push(event);
                    async { Ok(()) }
                },
            )
            .await
            .unwrap();
        let images = images.into_inner().unwrap();
        let [VncEvent::RawImage(place, pixels)] = images.as_slice() else {
            panic!("expected one image");
        };
        assert_eq!((place.x, place.y, place.width), (5, 6, width as u16));
        assert!(pixels == expected.as_flattened(), "{width}x{height}");
    }
}

/// Repeatable decode timing: `cargo test --release bench_zrle -- --ignored --nocapture`.
#[tokio::test]
#[ignore = "prints timings"]
async fn bench_zrle() {
    let (width, height) = (2560_u16, 1440_u16);
    let rect = Rect {
        x: 0,
        y: 0,
        width,
        height,
    };
    let tiles = usize::from(width.div_ceil(64)) * usize::from(height.div_ceil(64));
    let mut seed = 1_u32;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as u8
    };
    for name in ["true color", "palette", "plain rle"] {
        let mut data = Vec::new();
        for tile in 0..tiles {
            let rows = (usize::from(height) - tile / 40 * 64).min(64);
            match name {
                "true color" => {
                    data.push(0);
                    for at in 0..rows * 64 {
                        let shade = (at / 64 * 2) as u8;
                        data.extend([shade ^ (random() & 3), shade, shade / 2]);
                    }
                }
                "palette" => {
                    data.push(16);
                    data.extend((0..48).map(|_| random()));
                    data.extend((0..rows * 32).map(|_| random() & 0x33));
                }
                _ => {
                    data.push(128);
                    let mut left = rows * 64;
                    while left > 0 {
                        let run = usize::from(random() % 16 + 1).min(left);
                        data.extend([random() & 0xF0, 80, 80, run as u8 - 1]);
                        left -= run;
                    }
                }
            }
        }
        let mut compressor = flate2::Compress::new(flate2::Compression::fast(), true);
        let mut packed = Vec::with_capacity(data.len() + 65536);
        compressor
            .compress_vec(&data, &mut packed, flate2::FlushCompress::Sync)
            .unwrap();
        let packet = [&(packed.len() as u32).to_be_bytes()[..], &packed].concat();
        let mut times = Vec::new();
        for _ in 0..9 {
            let begun = std::time::Instant::now();
            Decoder::new()
                .decode(
                    &PixelFormat::rgba(),
                    &rect,
                    &mut packet.as_slice(),
                    &|_| async { Ok(()) },
                )
                .await
                .unwrap();
            times.push(begun.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        println!("{name}: {:.1} ms ({} KB)", times[4], packed.len() / 1024);
    }
}

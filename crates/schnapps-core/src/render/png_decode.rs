//! Minimal zero-dependency PNG decoder (zlib inflate + filters) for preview texture sampling.
//! Supports non-interlaced 8-bit greyscale, grey+alpha, RGB, RGBA and palette images
//! (16-bit channels keep their high byte). Output is always RGBA8.

/// A decoded image, RGBA8, rows top to bottom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgba8 {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// Width and height from a PNG header, without decoding pixels.
pub fn png_size(data: &[u8]) -> Result<(usize, usize), String> {
    if data.len() < 24 || !data.starts_with(b"\x89PNG\r\n\x1a\n") || &data[12..16] != b"IHDR" {
        return Err("not a PNG image".into());
    }
    let be = |o: usize| u32::from_be_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
    Ok((be(16), be(20)))
}

pub fn decode_png(data: &[u8]) -> Result<Rgba8, String> {
    let (width, height) = png_size(data)?;
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(format!("PNG size {width}x{height} out of range"));
    }
    let (depth, ctype, interlace) = (data[24], data[25], data[28]);
    if interlace != 0 {
        return Err("interlaced PNG is not supported by the preview decoder".into());
    }
    let channels = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format!("PNG colour type {ctype} not supported")),
    };
    if !(depth == 8 || (depth == 16 && ctype != 3)) {
        return Err(format!("PNG bit depth {depth} not supported by the preview decoder"));
    }
    let bpp = channels * usize::from(depth / 8);
    let mut idat = Vec::new();
    let mut palette: &[u8] = &[];
    let mut trns: &[u8] = &[];
    let mut o = 8;
    while o + 8 <= data.len() {
        let len = u32::from_be_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
        let tag = &data[o + 4..o + 8];
        let body = data.get(o + 8..o + 8 + len).ok_or("truncated PNG chunk")?;
        match tag {
            b"IDAT" => idat.extend_from_slice(body),
            b"PLTE" => palette = body,
            b"tRNS" => trns = body,
            b"IEND" => break,
            _ => {}
        }
        o += 12 + len;
    }
    if idat.len() < 2 {
        return Err("PNG has no image data".into());
    }
    if idat[0] & 0x0f != 8 {
        return Err("PNG image data is not a zlib/deflate stream".into());
    }
    let stride = width * bpp;
    let raw = inflate(&idat[2..], height * (stride + 1))?;
    if raw.len() < height * (stride + 1) {
        return Err("PNG image data too short".into());
    }
    let mut px = vec![0u8; height * stride];
    for y in 0..height {
        let filter = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (done, cur) = px.split_at_mut(y * stride);
        let cur = &mut cur[..stride];
        let prev = if y > 0 { &done[(y - 1) * stride..] } else { &[][..] };
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = if y > 0 { prev[i] } else { 0 };
            let c = if y > 0 && i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = src[i].wrapping_add(match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                4 => {
                    let p = i16::from(a) + i16::from(b) - i16::from(c);
                    let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
                    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                }
                f => return Err(format!("bad PNG filter {f}")),
            });
        }
    }
    let step = usize::from(depth / 8);
    let mut rgba = Vec::with_capacity(width * height * 4);
    for p in px.chunks_exact(bpp) {
        let ch = |k: usize| p[k * step];
        match ctype {
            0 => rgba.extend_from_slice(&[ch(0), ch(0), ch(0), 255]),
            2 => rgba.extend_from_slice(&[ch(0), ch(1), ch(2), 255]),
            3 => {
                let i = usize::from(p[0]);
                let c = palette.get(i * 3..i * 3 + 3).unwrap_or(&[0, 0, 0]);
                rgba.extend_from_slice(&[c[0], c[1], c[2], trns.get(i).copied().unwrap_or(255)]);
            }
            4 => rgba.extend_from_slice(&[ch(0), ch(0), ch(0), ch(1)]),
            _ => rgba.extend_from_slice(&[ch(0), ch(1), ch(2), ch(3)]),
        }
    }
    Ok(Rgba8 { width, height, rgba })
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u64,
    nbits: u32,
}

impl Bits<'_> {
    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.nbits < n {
            let b = *self.data.get(self.pos).ok_or("truncated deflate stream")?;
            self.pos += 1;
            self.bit |= u64::from(b) << self.nbits;
            self.nbits += 8;
        }
        Ok(())
    }
    fn get(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }
}

/// Canonical Huffman table: `counts[len]` and symbols sorted by code.
struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    fn new(lengths: &[u8]) -> Self {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[usize::from(l)] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[usize::from(offs[usize::from(l)])] = s as u16;
                offs[usize::from(l)] += 1;
            }
        }
        Self { counts, symbols }
    }
    fn decode(&self, b: &mut Bits<'_>) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return Ok(self.symbols[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("bad Huffman code".into())
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Raw deflate (RFC 1951) decoder; stops after the final block or `limit` output bytes.
pub(crate) fn inflate(data: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(limit);
    let mut b = Bits { data, pos: 0, bit: 0, nbits: 0 };
    loop {
        let last = b.get(1)?;
        match b.get(2)? {
            0 => {
                b.bit = 0;
                b.nbits = 0;
                let d = data.get(b.pos..b.pos + 4).ok_or("truncated stored block")?;
                let len = usize::from(u16::from_le_bytes([d[0], d[1]]));
                b.pos += 4;
                out.extend_from_slice(data.get(b.pos..b.pos + len).ok_or("truncated stored block")?);
                b.pos += len;
            }
            t @ (1 | 2) => {
                let (lit, dist) = if t == 1 {
                    let mut l = [8u8; 288];
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    (Huff::new(&l), Huff::new(&[5u8; 30]))
                } else {
                    let hlit = b.get(5)? as usize + 257;
                    let hdist = b.get(5)? as usize + 1;
                    let hclen = b.get(4)? as usize + 4;
                    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &i in &ORDER[..hclen] {
                        cl[i] = b.get(3)? as u8;
                    }
                    let clh = Huff::new(&cl);
                    let mut lens = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let sym = clh.decode(&mut b)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or("repeat with no previous length")?;
                                for _ in 0..3 + b.get(2)? {
                                    lens.push(prev);
                                }
                            }
                            17 => lens.resize(lens.len() + 3 + b.get(3)? as usize, 0),
                            _ => lens.resize(lens.len() + 11 + b.get(7)? as usize, 0),
                        }
                    }
                    if lens.len() > hlit + hdist {
                        return Err("bad code lengths".into());
                    }
                    (Huff::new(&lens[..hlit]), Huff::new(&lens[hlit..]))
                };
                loop {
                    let sym = usize::from(lit.decode(&mut b)?);
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let i = sym - 257;
                        if i >= 29 {
                            return Err("bad length symbol".into());
                        }
                        let len = usize::from(LEN_BASE[i]) + b.get(u32::from(LEN_EXTRA[i]))? as usize;
                        let di = usize::from(dist.decode(&mut b)?);
                        if di >= 30 {
                            return Err("bad distance symbol".into());
                        }
                        let d = usize::from(DIST_BASE[di]) + b.get(u32::from(DIST_EXTRA[di]))? as usize;
                        if d > out.len() {
                            return Err("distance too far back".into());
                        }
                        let start = out.len() - d;
                        for k in 0..len {
                            out.push(out[start + k]);
                        }
                    }
                    if out.len() > limit {
                        return Err("deflate output larger than expected".into());
                    }
                }
            }
            _ => return Err("bad deflate block type".into()),
        }
        if last == 1 || out.len() >= limit {
            return Ok(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_png_written_by_the_preview_encoder() {
        // 3x2 RGB gradient through the renderer's own (fixed-Huffman, LZ77) encoder.
        let rgb: Vec<u8> = (0..18).map(|i| (i * 13) as u8).collect();
        let png = crate::render::encode_png_rgb(3, 2, rgb.clone());
        let img = decode_png(&png).unwrap();
        assert_eq!((img.width, img.height), (3, 2));
        let back: Vec<u8> = img.rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(back, rgb);
    }

    #[test]
    fn decodes_repetitive_image() {
        let rgb: Vec<u8> = (0..64 * 64 * 3).map(|i| ((i / 7) % 5 * 40) as u8).collect();
        let png = crate::render::encode_png_rgb(64, 64, rgb.clone());
        let img = decode_png(&png).unwrap();
        let back: Vec<u8> = img.rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(back, rgb);
    }

    #[test]
    fn decodes_dynamic_huffman_png_like_imagemagick() {
        // Dynamic-Huffman RGB PNG from the repo; reference sum from `magick ... rgba:-`.
        let data = include_bytes!("../../../../assets/readme_benchmarks.png");
        let img = decode_png(data).unwrap();
        assert_eq!(img.rgba.len(), 12_960_000);
        assert_eq!(img.rgba.iter().map(|&b| u64::from(b)).sum::<u64>(), 1_174_530_372);
    }

    #[test]
    fn decodes_zlib_png() {
        // 4x2 RGB (200, 50, 50) written by Python's zlib.
        let data = [137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 2, 8, 2, 0, 0, 0, 240, 202, 234, 52, 0, 0, 0, 16, 73, 68, 65, 84, 120, 218, 99, 56, 97, 100, 4, 71, 12, 200, 28, 0, 126, 170, 9, 97, 36, 64, 19, 175, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130];
        let img = decode_png(&data).unwrap();
        assert_eq!((img.width, img.height), (4, 2));
        assert!(img.rgba.chunks(4).all(|p| p == [200, 50, 50, 255]));
    }

    #[test]
    fn roundtrip_odd_size_through_own_encoder() {
        let rgb: Vec<u8> = (0..37 * 11 * 3).map(|i| (i * 7 % 251) as u8).collect();
        let img = decode_png(&crate::render::encode_png_rgb(37, 11, rgb.clone())).unwrap();
        assert_eq!((img.width, img.height), (37, 11));
        assert_eq!(img.rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect::<Vec<_>>(), rgb);
    }

    #[test]
    fn zlib_stored_block_after_header() {
        // zlib header + one final stored block "hi" (decode_png skips the 2-byte header).
        let z = [0x78, 0x01, 0x01, 0x02, 0x00, 0xfd, 0xff, b'h', b'i'];
        assert_eq!(z[0] & 0x0f, 8);
        assert_eq!(inflate(&z[2..], 2).unwrap(), b"hi");
    }

    #[test]
    fn stored_block() {
        // final stored block holding "abc"
        let data = [0x01, 3, 0, 0xFC, 0xFF, b'a', b'b', b'c'];
        assert_eq!(inflate(&data, 3).unwrap(), b"abc");
    }
}

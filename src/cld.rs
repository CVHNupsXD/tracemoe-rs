use crate::domain::{ColorLayoutVector, SquaredL2};
use crate::preprocess::PreparedFrame;
use crate::traits::{DistanceMetric, FeatureExtractor};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use thiserror::Error;

pub const CLD_DIM: usize = 33;
pub const CLD_PACKED_BYTES: usize = 21;
pub const LOW_AC_ENERGY_WARN: u32 = 25;

/// Measured variance-descending permutation of the 33-D MPEG-7 CLD dimensions
/// (first 16 dims carry ~88.8% of total Euclidean variance).
pub const CLD_VAR_PERM: [usize; CLD_DIM] = [
    0, 21, 27, 2, 5, 1, 3, 23, 29, 4, 28, 32, 6, 31, 7, 22, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 24, 25, 26, 30,
];

pub const ARRAY_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const ARRAY_COSIN: [[f32; 8]; 8] = [
    [
        3.535534e-1,
        3.535534e-1,
        3.535534e-1,
        3.535534e-1,
        3.535534e-1,
        3.535534e-1,
        3.535534e-1,
        3.535534e-1,
    ],
    [
        4.903926e-1,
        4.157348e-1,
        2.777851e-1,
        9.754516e-2,
        -9.754516e-2,
        -2.777851e-1,
        -4.157348e-1,
        -4.903926e-1,
    ],
    [
        4.619398e-1,
        1.913417e-1,
        -1.913417e-1,
        -4.619398e-1,
        -4.619398e-1,
        -1.913417e-1,
        1.913417e-1,
        4.619398e-1,
    ],
    [
        4.157348e-1,
        -9.754516e-2,
        -4.903926e-1,
        -2.777851e-1,
        2.777851e-1,
        4.903926e-1,
        9.754516e-2,
        -4.157348e-1,
    ],
    [
        3.535534e-1,
        -3.535534e-1,
        -3.535534e-1,
        3.535534e-1,
        3.535534e-1,
        -3.535534e-1,
        -3.535534e-1,
        3.535534e-1,
    ],
    [
        2.777851e-1,
        -4.903926e-1,
        9.754516e-2,
        4.157348e-1,
        -4.157348e-1,
        -9.754516e-2,
        4.903926e-1,
        -2.777851e-1,
    ],
    [
        1.913417e-1,
        -4.619398e-1,
        4.619398e-1,
        -1.913417e-1,
        -1.913417e-1,
        4.619398e-1,
        -4.619398e-1,
        1.913417e-1,
    ],
    [
        9.754516e-2,
        -2.777851e-1,
        4.157348e-1,
        -4.903926e-1,
        4.903926e-1,
        -4.157348e-1,
        2.777851e-1,
        -9.754516e-2,
    ],
];

#[derive(Debug, Error)]
pub enum CldError {
    #[error("invalid base64url hash: {0}")]
    InvalidBase64(#[from] base64::DecodeError),
    #[error("invalid packed CLD length: expected {CLD_PACKED_BYTES} bytes, got {0}")]
    InvalidLength(usize),
}

/// Encapsulated MPEG-7 Color Layout Descriptor extractor (`soruly/trace.moe-id` parity).
#[derive(Debug, Default, Clone, Copy)]
pub struct Mpeg7CldExtractor;

impl Mpeg7CldExtractor {
    pub const fn new() -> Self {
        Self
    }
}

impl FeatureExtractor for Mpeg7CldExtractor {
    fn extract(&self, frame: &PreparedFrame) -> ColorLayoutVector {
        ColorLayoutVector::new(extract_color_layout_raw(
            frame.rgb(),
            frame.width(),
            frame.height(),
            3,
        ))
    }

    fn name(&self) -> &'static str {
        "mpeg7-cld-33d"
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct UnweightedL2Metric;

impl DistanceMetric for UnweightedL2Metric {
    fn distance(&self, a: &ColorLayoutVector, b: &ColorLayoutVector) -> f64 {
        f64::from(l2_squared_u32(a.as_array(), b.as_array()).get())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Mpeg7WeightedMetric;

impl DistanceMetric for Mpeg7WeightedMetric {
    fn distance(&self, a: &ColorLayoutVector, b: &ColorLayoutVector) -> f64 {
        mpeg7_weighted_distance(a.as_array(), b.as_array())
    }
}

#[inline]
pub(crate) fn ac_energy_raw(v: &[u8; CLD_DIM]) -> u32 {
    let mut energy = 0u32;
    for &val in &v[1..21] {
        let d = i32::from(val) - 16;
        energy += (d * d) as u32;
    }
    for &val in &v[22..27] {
        let d = i32::from(val) - 16;
        energy += (d * d) as u32;
    }
    for &val in &v[28..33] {
        let d = i32::from(val) - 16;
        energy += (d * d) as u32;
    }
    energy
}

#[inline]
fn quant_ydc(i: i32) -> i32 {
    if i > 192 {
        112 + ((i - 192) >> 2)
    } else if i > 160 {
        96 + ((i - 160) >> 1)
    } else if i > 96 {
        32 + (i - 96)
    } else if i > 64 {
        16 + ((i - 64) >> 1)
    } else {
        i >> 2
    }
}

#[inline]
fn quant_cdc(i: i32) -> i32 {
    if i > 191 {
        63
    } else if i > 160 {
        56 + ((i - 160) >> 2)
    } else if i > 144 {
        48 + ((i - 144) >> 1)
    } else if i > 112 {
        16 + (i - 112)
    } else if i > 96 {
        8 + ((i - 96) >> 1)
    } else if i > 64 {
        (i - 64) >> 2
    } else {
        0
    }
}

#[inline]
fn quant_ac(i: i32) -> i32 {
    let val = i.clamp(-256, 255);
    let abs_val = val.abs();
    let mut j = if abs_val > 127 {
        64 + (abs_val >> 2)
    } else if abs_val > 63 {
        32 + (abs_val >> 1)
    } else {
        abs_val
    };
    if val < 0 {
        j = -j;
    }
    j + 128
}

fn fdct(shapes: &mut [i32; 64]) {
    let mut dct_buf = [0.0f32; 64];
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0f32;
            for k in 0..8 {
                s += ARRAY_COSIN[j][k] * (shapes[8 * i + k] as f32);
            }
            dct_buf[8 * i + j] = s;
        }
    }
    for j in 0..8 {
        for i in 0..8 {
            let mut s = 0.0f32;
            for k in 0..8 {
                s += ARRAY_COSIN[i][k] * dct_buf[8 * k + j];
            }
            shapes[8 * i + j] = (s + 0.499_999_f32).floor() as i32;
        }
    }
}

pub fn extract_color_layout_raw(
    data: &[u8],
    width: u32,
    height: u32,
    channels: usize,
) -> [u8; CLD_DIM] {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || channels < 3 || data.len() < w * h * channels {
        return [0u8; CLD_DIM];
    }

    let mut sum_r = [0.0f32; 64];
    let mut sum_g = [0.0f32; 64];
    let mut sum_b = [0.0f32; 64];

    let mut x_start = [0usize; 9];
    let mut y_start = [0usize; 9];
    for i in 0..=8 {
        x_start[i] = (i * w).div_ceil(8);
        y_start[i] = (i * h).div_ceil(8);
    }

    let mut ptr = 0usize;
    for by in 0..8 {
        for _y in y_start[by]..y_start[by + 1] {
            for bx in 0..8 {
                let k_idx = (by << 3) + bx;
                let mut sr = sum_r[k_idx];
                let mut sg = sum_g[k_idx];
                let mut sb = sum_b[k_idx];
                for _x in x_start[bx]..x_start[bx + 1] {
                    sr += f32::from(data[ptr]);
                    sg += f32::from(data[ptr + 1]);
                    sb += f32::from(data[ptr + 2]);
                    ptr += channels;
                }
                sum_r[k_idx] = sr;
                sum_g[k_idx] = sg;
                sum_b[k_idx] = sb;
            }
        }
    }

    let mut shape_y = [0i32; 64];
    let mut shape_cb = [0i32; 64];
    let mut shape_cr = [0i32; 64];

    for by in 0..8 {
        let bh = y_start[by + 1] - y_start[by];
        for bx in 0..8 {
            let bw = x_start[bx + 1] - x_start[bx];
            let count = bw * bh;
            let k_idx = (by << 3) + bx;
            if count != 0 {
                let inv = 1.0f32 / ((count * 256) as f32);
                let r = sum_r[k_idx] * inv;
                let g = sum_g[k_idx] * inv;
                let b = sum_b[k_idx] * inv;
                let yy = 0.299f32 * r + 0.587f32 * g + 0.114f32 * b;
                shape_y[k_idx] = (219.0f32 * yy + 16.5f32).floor() as i32;
                shape_cb[k_idx] = (126.336f32 * (b - yy) + 128.5f32).floor() as i32;
                shape_cr[k_idx] = (159.712f32 * (r - yy) + 128.5f32).floor() as i32;
            }
        }
    }

    fdct(&mut shape_y);
    fdct(&mut shape_cb);
    fdct(&mut shape_cr);

    let mut out = [0u8; CLD_DIM];
    out[0] = (quant_ydc(shape_y[0] >> 3) >> 1).clamp(0, 63) as u8;
    out[21] = quant_cdc(shape_cb[0] >> 3).clamp(0, 63) as u8;
    out[27] = quant_cdc(shape_cr[0] >> 3).clamp(0, 63) as u8;

    for i in 1..21 {
        let zz = ARRAY_ZIGZAG[i];
        out[i] = (quant_ac(shape_y[zz] >> 1) >> 3).clamp(0, 31) as u8;
    }
    for i in 1..6 {
        let zz = ARRAY_ZIGZAG[i];
        out[21 + i] = (quant_ac(shape_cb[zz]) >> 3).clamp(0, 31) as u8;
        out[27 + i] = (quant_ac(shape_cr[zz]) >> 3).clamp(0, 31) as u8;
    }

    out
}

pub(crate) fn pack_21_raw(v: &[u8; CLD_DIM]) -> [u8; CLD_PACKED_BYTES] {
    let mut hi: u128 = u128::from(v[0] & 0x3F) << 122;
    for i in 1..21 {
        hi |= u128::from(v[i] & 0x1F) << (122 - i * 5);
    }
    hi |= u128::from(v[21] & 0x3F) << 16;

    let lo: u64 = (u64::from(v[22] & 0x1F) << 59)
        | (u64::from(v[23] & 0x1F) << 54)
        | (u64::from(v[24] & 0x1F) << 49)
        | (u64::from(v[25] & 0x1F) << 44)
        | (u64::from(v[26] & 0x1F) << 39)
        | (u64::from(v[27] & 0x3F) << 33)
        | (u64::from(v[28] & 0x1F) << 28)
        | (u64::from(v[29] & 0x1F) << 23)
        | (u64::from(v[30] & 0x1F) << 18)
        | (u64::from(v[31] & 0x1F) << 13)
        | (u64::from(v[32] & 0x1F) << 8);

    let mut bytes = [0u8; CLD_PACKED_BYTES];
    bytes[0..14].copy_from_slice(&hi.to_be_bytes()[0..14]);
    bytes[14..21].copy_from_slice(&lo.to_be_bytes()[0..7]);
    bytes
}

pub(crate) fn unpack_21_raw(bytes: &[u8; CLD_PACKED_BYTES]) -> [u8; CLD_DIM] {
    let mut hi_bytes = [0u8; 16];
    hi_bytes[0..14].copy_from_slice(&bytes[0..14]);
    let hi = u128::from_be_bytes(hi_bytes);

    let mut lo_bytes = [0u8; 8];
    lo_bytes[0..7].copy_from_slice(&bytes[14..21]);
    let lo = u64::from_be_bytes(lo_bytes);

    let mut v = [0u8; CLD_DIM];
    v[0] = ((hi >> 122) & 0x3F) as u8;
    for i in 1..21 {
        v[i] = ((hi >> (122 - i * 5)) & 0x1F) as u8;
    }
    v[21] = ((hi >> 16) & 0x3F) as u8;

    v[22] = ((lo >> 59) & 0x1F) as u8;
    v[23] = ((lo >> 54) & 0x1F) as u8;
    v[24] = ((lo >> 49) & 0x1F) as u8;
    v[25] = ((lo >> 44) & 0x1F) as u8;
    v[26] = ((lo >> 39) & 0x1F) as u8;
    v[27] = ((lo >> 33) & 0x3F) as u8;
    v[28] = ((lo >> 28) & 0x1F) as u8;
    v[29] = ((lo >> 23) & 0x1F) as u8;
    v[30] = ((lo >> 18) & 0x1F) as u8;
    v[31] = ((lo >> 13) & 0x1F) as u8;
    v[32] = ((lo >> 8) & 0x1F) as u8;

    v
}

pub(crate) fn encode_base64url_raw(v: &[u8; CLD_DIM]) -> String {
    URL_SAFE_NO_PAD.encode(pack_21_raw(v))
}

pub(crate) fn decode_base64url_raw(hash: &str) -> Result<[u8; CLD_DIM], CldError> {
    let raw = URL_SAFE_NO_PAD.decode(hash.trim())?;
    if raw.len() != CLD_PACKED_BYTES {
        return Err(CldError::InvalidLength(raw.len()));
    }
    let mut arr = [0u8; CLD_PACKED_BYTES];
    arr.copy_from_slice(&raw);
    Ok(unpack_21_raw(&arr))
}

#[inline]
pub fn l2_squared_u32(a: &[u8; CLD_DIM], b: &[u8; CLD_DIM]) -> SquaredL2 {
    let mut acc = 0u32;
    for i in 0..32 {
        let d = i32::from(a[i]) - i32::from(b[i]);
        acc += (d * d) as u32;
    }
    let d32 = i32::from(a[32]) - i32::from(b[32]);
    acc += (d32 * d32) as u32;
    SquaredL2::new(acc)
}

#[inline]
pub fn permute_cld_i16(v: &[u8; CLD_DIM]) -> [i16; CLD_DIM] {
    let mut out = [0i16; CLD_DIM];
    for i in 0..CLD_DIM {
        out[i] = i16::from(v[CLD_VAR_PERM[i]]);
    }
    out
}

/// Overflow-free `u16` L2^2 for variance-permuted CLD vectors (`0..=63`, `D_max = 40,737 < 65,535`).
#[inline]
pub fn l2_squared_cld_i16(a: &[i16; CLD_DIM], b: &[i16; CLD_DIM]) -> u32 {
    let mut acc0 = 0u16;
    for i in 0..16 {
        let d = a[i] - b[i];
        acc0 = acc0.wrapping_add((d * d) as u16);
    }
    let mut acc1 = 0u16;
    for i in 16..32 {
        let d = a[i] - b[i];
        acc1 = acc1.wrapping_add((d * d) as u16);
    }
    let d32 = a[32] - b[32];
    u32::from(acc0) + u32::from(acc1) + u32::from((d32 * d32) as u16)
}

/// Exact variance-ordered Partial Distance Search (Bei & Gray 1985) using 16-lane `i16` blocks.
/// Returns `>= best` early if the first 16 high-variance dims already reach or exceed `best`.
#[inline]
pub fn l2_squared_cld_pds(a: &[i16; CLD_DIM], b: &[i16; CLD_DIM], best: u32) -> u32 {
    let mut acc0 = 0u16;
    for i in 0..16 {
        let d = a[i] - b[i];
        acc0 = acc0.wrapping_add((d * d) as u16);
    }
    let p0 = u32::from(acc0);
    if p0 >= best {
        return p0;
    }
    let mut acc1 = 0u16;
    for i in 16..32 {
        let d = a[i] - b[i];
        acc1 = acc1.wrapping_add((d * d) as u16);
    }
    let d32 = a[32] - b[32];
    p0 + u32::from(acc1) + u32::from((d32 * d32) as u16)
}

#[inline]
pub(crate) fn similarity_from_l2_sq_raw(l2_sq: u32) -> f32 {
    ((255.0f32 - (l2_sq as f32)) / 255.0f32).clamp(0.0, 1.0)
}

pub fn mpeg7_weighted_distance(a: &[u8; CLD_DIM], b: &[u8; CLD_DIM]) -> f64 {
    let y_w = [2.0f64, 2.0, 2.0, 1.0, 1.0, 1.0];
    let cb_w = [2.0f64, 1.0, 1.0, 1.0, 1.0, 1.0];
    let cr_w = [4.0f64, 2.0, 2.0, 1.0, 1.0, 1.0];

    let mut sum_y = 0.0f64;
    for j in 0..21 {
        let w = if j < y_w.len() { y_w[j] } else { 1.0 };
        let d = f64::from(a[j]) - f64::from(b[j]);
        sum_y += w * d * d;
    }
    let mut sum_cb = 0.0f64;
    let mut sum_cr = 0.0f64;
    for j in 0..6 {
        let d_cb = f64::from(a[21 + j]) - f64::from(b[21 + j]);
        sum_cb += cb_w[j] * d_cb * d_cb;
        let d_cr = f64::from(a[27 + j]) - f64::from(b[27 + j]);
        sum_cr += cr_w[j] * d_cr * d_cr;
    }

    sum_y.sqrt() + sum_cb.sqrt() + sum_cr.sqrt()
}

pub(crate) fn flip_horizontal_raw(v: &[u8; CLD_DIM]) -> [u8; CLD_DIM] {
    let mut out = *v;
    for i in 1..21 {
        if (ARRAY_ZIGZAG[i] % 8) % 2 == 1 {
            out[i] = 32u8.saturating_sub(out[i]).min(31);
        }
    }
    for i in 1..6 {
        if (ARRAY_ZIGZAG[i] % 8) % 2 == 1 {
            out[21 + i] = 32u8.saturating_sub(out[21 + i]).min(31);
            out[27 + i] = 32u8.saturating_sub(out[27 + i]).min(31);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_unpack_and_base64url_roundtrip() {
        let vec = ColorLayoutVector::new([
            59, 16, 16, 15, 15, 15, 16, 15, 16, 16, 15, 16, 15, 15, 15, 16, 15, 16, 16, 15, 16, 0,
            16, 16, 16, 16, 15, 41, 16, 16, 16, 16, 16,
        ]);
        let packed = vec.pack_21();
        assert_eq!(packed.unpack(), vec);

        let hash = vec.encode_base64url();
        assert_eq!(hash.len(), 28);
        assert_eq!(ColorLayoutVector::decode_base64url(&hash).ok(), Some(vec));
    }

    #[test]
    fn test_extract_and_horizontal_flip_invariance() {
        let w = 64u32;
        let h = 48u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let mut flipped_rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                let r = ((x * 4) % 256) as u8;
                let g = ((y * 5) % 256) as u8;
                let b = (((x + y) * 2) % 256) as u8;
                rgb[idx] = r;
                rgb[idx + 1] = g;
                rgb[idx + 2] = b;

                let fx = w - 1 - x;
                let fidx = ((y * w + fx) * 3) as usize;
                flipped_rgb[fidx] = r;
                flipped_rgb[fidx + 1] = g;
                flipped_rgb[fidx + 2] = b;
            }
        }

        let v = ColorLayoutVector::new(extract_color_layout_raw(&rgb, w, h, 3));
        let v_flip_px = ColorLayoutVector::new(extract_color_layout_raw(&flipped_rgb, w, h, 3));
        let v_flip_dct = v.flip_horizontal();
        let dist = l2_squared_u32(v_flip_px.as_array(), v_flip_dct.as_array()).get();
        assert!(
            dist <= 8,
            "expected DCT flip to closely match pixel flip, got L2^2={dist}"
        );
    }

    #[test]
    fn test_ac_energy() {
        let mut flat = [16u8; CLD_DIM];
        flat[0] = 4;
        flat[21] = 31;
        flat[27] = 33;
        assert_eq!(ColorLayoutVector::new(flat).ac_energy().get(), 0);

        let mut scene = flat;
        scene[1] = 9;
        scene[2] = 21;
        assert_eq!(ColorLayoutVector::new(scene).ac_energy().get(), 49 + 25);
    }

    #[test]
    fn test_pack_21_bit_exact_against_reference() {
        fn ref_pack_21(v: &[u8; CLD_DIM]) -> [u8; CLD_PACKED_BYTES] {
            let mut bytes = [0u8; CLD_PACKED_BYTES];
            let mut bit_offset = 0usize;
            let mut write_bits = |val: u8, num_bits: usize| {
                for i in (0..num_bits).rev() {
                    let bit = (val >> i) & 1;
                    let byte_idx = bit_offset >> 3;
                    let bit_idx = 7 - (bit_offset & 7);
                    bytes[byte_idx] |= bit << bit_idx;
                    bit_offset += 1;
                }
            };
            write_bits(v[0], 6);
            for &c in &v[1..21] {
                write_bits(c, 5);
            }
            write_bits(v[21], 6);
            for &c in &v[22..27] {
                write_bits(c, 5);
            }
            write_bits(v[27], 6);
            for &c in &v[28..33] {
                write_bits(c, 5);
            }
            bytes
        }

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..1000 {
            let mut v = [0u8; CLD_DIM];
            for (i, slot) in v.iter_mut().enumerate() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *slot = if i == 0 || i == 21 || i == 27 {
                    (rng % 64) as u8
                } else {
                    (rng % 32) as u8
                };
            }
            let packed = pack_21_raw(&v);
            assert_eq!(packed, ref_pack_21(&v));
            assert_eq!(unpack_21_raw(&packed), v);
        }
    }

    #[test]
    fn test_var_perm_is_bijection() {
        let mut seen = [false; CLD_DIM];
        for &idx in &CLD_VAR_PERM {
            assert!(idx < CLD_DIM);
            assert!(!seen[idx]);
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn test_u16_pds_matches_u32_exact() {
        let mut a_max = [31u8; CLD_DIM];
        a_max[0] = 63;
        a_max[21] = 63;
        a_max[27] = 63;
        let b_zero = [0u8; CLD_DIM];
        let pa_max = permute_cld_i16(&a_max);
        let pb_zero = permute_cld_i16(&b_zero);
        assert_eq!(l2_squared_cld_i16(&pa_max, &pb_zero), 40_737);
        assert_eq!(l2_squared_u32(&a_max, &b_zero).get(), 40_737);

        let mut rng = 0x9876_5432_10FE_DCBAu64;
        for _ in 0..2000 {
            let mut a = [0u8; CLD_DIM];
            let mut b = [0u8; CLD_DIM];
            for i in 0..CLD_DIM {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let hi = if i == 0 || i == 21 || i == 27 { 64 } else { 32 };
                a[i] = (rng % hi) as u8;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                b[i] = (rng % hi) as u8;
            }
            let exact = l2_squared_u32(&a, &b).get();
            let pa = permute_cld_i16(&a);
            let pb = permute_cld_i16(&b);
            assert_eq!(l2_squared_cld_i16(&pa, &pb), exact);

            let best = exact.saturating_add(5);
            assert_eq!(l2_squared_cld_pds(&pa, &pb, best), exact);
            if exact > 0 {
                let tight = exact / 2;
                assert!(l2_squared_cld_pds(&pa, &pb, tight) >= tight);
            }
        }
    }
}

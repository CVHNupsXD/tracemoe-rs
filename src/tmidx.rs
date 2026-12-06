use crate::cld::{CLD_DIM, CLD_PACKED_BYTES};
use crate::domain::{AnilistId, ColorLayoutVector, FileId, FileIndex, PackedCld};
use crate::pq_unroll_score;
use crate::traits::VectorQuantizer;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};

pub const TMIDX_VERSION: u32 = 1;
pub const SPAN_RECORD_BYTES: usize = 28;
pub const PQ_M: usize = 8;
pub const PQ_K: usize = 256;

/// Frequency-aware 8-subspace partitioning of the 33-D MPEG-7 CLD vector.
pub const PQ_RANGES: [(usize, usize); PQ_M] = [
    (0, 4),   // Y_DC + Y_AC1..3
    (4, 8),   // Y_AC4..7
    (8, 12),  // Y_AC8..11
    (12, 16), // Y_AC12..15
    (16, 21), // Y_AC16..20 (5 dims)
    (21, 25), // Cb_DC + Cb_AC1..3
    (25, 29), // Cb_AC4..5 + Cr_DC + Cr_AC1
    (29, 33), // Cr_AC2..5
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexManifest {
    version: u32,
    raw_frame_count: u64,
    span_count: u64,
    file_count: u32,
    ivf_k: u32,
    dedup_l2: u32,
    min_ac_energy: u32,
}

impl IndexManifest {
    pub const fn new(
        raw_frame_count: u64,
        span_count: u64,
        file_count: u32,
        ivf_k: u32,
        dedup_l2: u32,
        min_ac_energy: u32,
    ) -> Self {
        Self {
            version: TMIDX_VERSION,
            raw_frame_count,
            span_count,
            file_count,
            ivf_k,
            dedup_l2,
            min_ac_energy,
        }
    }

    pub const fn raw_frame_count(&self) -> u64 {
        self.raw_frame_count
    }
    pub const fn span_count(&self) -> u64 {
        self.span_count
    }
    pub const fn file_count(&self) -> u32 {
        self.file_count
    }
    pub const fn ivf_k(&self) -> u32 {
        self.ivf_k
    }
}

#[derive(Debug, Clone)]
pub struct FileEntry {
    id: FileId,
    anilist_id: AnilistId,
    episode_start: Option<i16>,
    episode_end: Option<i16>,
    duration: f32,
    filename: String,
}

impl FileEntry {
    pub const fn new(
        id: FileId,
        anilist_id: AnilistId,
        episode_start: Option<i16>,
        episode_end: Option<i16>,
        duration: f32,
        filename: String,
    ) -> Self {
        Self {
            id,
            anilist_id,
            episode_start,
            episode_end,
            duration,
            filename,
        }
    }

    pub const fn id(&self) -> FileId {
        self.id
    }
    pub const fn anilist_id(&self) -> AnilistId {
        self.anilist_id
    }
    pub const fn duration(&self) -> f32 {
        self.duration
    }
    pub fn filename(&self) -> &str {
        &self.filename
    }

    pub fn episode_string(&self) -> String {
        match (self.episode_start, self.episode_end) {
            (Some(s), Some(e)) if s != e => format!("{s}-{e}"),
            (Some(s), _) => s.to_string(),
            _ => String::new(),
        }
    }

    pub fn write_all<W: Write>(files: &[Self], w: &mut W) -> io::Result<()> {
        w.write_all(&(files.len() as u32).to_le_bytes())?;
        for f in files {
            w.write_all(&f.id.get().to_le_bytes())?;
            w.write_all(&f.anilist_id.get().to_le_bytes())?;
            w.write_all(&f.episode_start.unwrap_or(i16::MIN).to_le_bytes())?;
            w.write_all(&f.episode_end.unwrap_or(i16::MIN).to_le_bytes())?;
            w.write_all(&f.duration.to_le_bytes())?;
            let name_bytes = f.filename.as_bytes();
            let len = name_bytes.len().min(usize::from(u16::MAX)) as u16;
            w.write_all(&len.to_le_bytes())?;
            w.write_all(&name_bytes[..usize::from(len)])?;
        }
        Ok(())
    }

    pub fn read_all<R: Read>(r: &mut R) -> io::Result<Vec<Self>> {
        let mut count_buf = [0u8; 4];
        r.read_exact(&mut count_buf)?;
        let count = u32::from_le_bytes(count_buf) as usize;
        let mut files = Vec::with_capacity(count);
        for _ in 0..count {
            let mut hdr = [0u8; 18];
            r.read_exact(&mut hdr)?;
            let id = FileId::new(u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]));
            let anilist_id = AnilistId::new(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
            let ep_s = i16::from_le_bytes([hdr[8], hdr[9]]);
            let ep_e = i16::from_le_bytes([hdr[10], hdr[11]]);
            let duration = f32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
            let name_len = usize::from(u16::from_le_bytes([hdr[16], hdr[17]]));
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf)?;
            let filename = String::from_utf8_lossy(&name_buf).into_owned();
            files.push(Self {
                id,
                anilist_id,
                episode_start: if ep_s == i16::MIN { None } else { Some(ep_s) },
                episode_end: if ep_e == i16::MIN { None } else { Some(ep_e) },
                duration,
                filename,
            });
        }
        Ok(files)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DecodedSpan {
    vector: ColorLayoutVector,
    file_idx: FileIndex,
    from_sec: f32,
    to_sec: f32,
}

impl DecodedSpan {
    pub const fn vector(&self) -> &ColorLayoutVector {
        &self.vector
    }
    pub const fn file_idx(&self) -> FileIndex {
        self.file_idx
    }
    pub const fn from_sec(&self) -> f32 {
        self.from_sec
    }
    pub const fn to_sec(&self) -> f32 {
        self.to_sec
    }
}

pub struct SpanRecord;

impl SpanRecord {
    #[inline]
    pub fn encode(
        vec: &ColorLayoutVector,
        file_idx: FileIndex,
        from_sec: f32,
        to_sec: f32,
    ) -> [u8; SPAN_RECORD_BYTES] {
        let mut out = [0u8; SPAN_RECORD_BYTES];
        let packed = vec.pack_21();
        out[..CLD_PACKED_BYTES].copy_from_slice(packed.as_bytes());

        let f_clamped = file_idx.get().min(0x00FF_FFFF);
        out[21] = (f_clamped & 0xFF) as u8;
        out[22] = ((f_clamped >> 8) & 0xFF) as u8;
        out[23] = ((f_clamped >> 16) & 0xFF) as u8;

        let from_cs = (from_sec.max(0.0) * 100.0).round() as u32;
        let from_clamped = from_cs.min(0x00FF_FFFF);
        out[24] = (from_clamped & 0xFF) as u8;
        out[25] = ((from_clamped >> 8) & 0xFF) as u8;
        out[26] = ((from_clamped >> 16) & 0xFF) as u8;

        let span_ds = ((to_sec - from_sec).max(0.0) * 10.0).round() as u32;
        out[27] = span_ds.min(255) as u8;
        out
    }

    #[inline]
    pub fn decode(bytes: &[u8; SPAN_RECORD_BYTES]) -> DecodedSpan {
        let mut packed = [0u8; CLD_PACKED_BYTES];
        packed.copy_from_slice(&bytes[..CLD_PACKED_BYTES]);
        let vector = PackedCld::new(packed).unpack();

        let file_idx = FileIndex::new(
            u32::from(bytes[21]) | (u32::from(bytes[22]) << 8) | (u32::from(bytes[23]) << 16),
        );
        let from_cs =
            u32::from(bytes[24]) | (u32::from(bytes[25]) << 8) | (u32::from(bytes[26]) << 16);
        let from_sec = (from_cs as f32) / 100.0;
        let to_sec = from_sec + (f32::from(bytes[27]) / 10.0);

        DecodedSpan {
            vector,
            file_idx,
            from_sec,
            to_sec,
        }
    }
}

#[inline]
pub fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

const SUB4_MAP: [(usize, usize); 7] = [(0, 0), (1, 4), (2, 8), (3, 12), (5, 21), (6, 25), (7, 29)];

/// 8-subspace Residual Product Quantization codebooks (33 * 256 * 4 = 33,792 bytes).
#[derive(Debug, Clone)]
pub struct ResidualPqQuantizer {
    data: Vec<f32>,
    subspace_offsets: [usize; PQ_M],
    sub4: [[[f32; PQ_K]; 4]; 7],
    sub5: [[f32; PQ_K]; 5],
    half_norms: [[f32; PQ_K]; PQ_M],
}

impl ResidualPqQuantizer {
    pub fn new_empty() -> Self {
        let mut offsets = [0usize; PQ_M];
        let mut total = 0usize;
        for m in 0..PQ_M {
            offsets[m] = total;
            let (s, e) = PQ_RANGES[m];
            total += PQ_K * (e - s);
        }
        Self {
            data: vec![0.0f32; total],
            subspace_offsets: offsets,
            sub4: [[[0.0f32; PQ_K]; 4]; 7],
            sub5: [[0.0f32; PQ_K]; 5],
            half_norms: [[0.0f32; PQ_K]; PQ_M],
        }
    }

    fn rebuild_soa(&mut self) {
        for (slot, &(m, _)) in SUB4_MAP.iter().enumerate() {
            let off = self.subspace_offsets[m];
            for k in 0..PQ_K {
                let base = off + k * 4;
                let c0 = self.data[base];
                let c1 = self.data[base + 1];
                let c2 = self.data[base + 2];
                let c3 = self.data[base + 3];
                self.sub4[slot][0][k] = c0;
                self.sub4[slot][1][k] = c1;
                self.sub4[slot][2][k] = c2;
                self.sub4[slot][3][k] = c3;
                self.half_norms[m][k] = 0.5 * (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
            }
        }
        let off4 = self.subspace_offsets[4];
        for k in 0..PQ_K {
            let base = off4 + k * 5;
            let mut norm2 = 0.0f32;
            for j in 0..5 {
                let c = self.data[base + j];
                self.sub5[j][k] = c;
                norm2 += c * c;
            }
            self.half_norms[4][k] = 0.5 * norm2;
        }
    }

    pub fn train(residuals: &[[f32; CLD_DIM]], iters: usize) -> Self {
        let mut cb = Self::new_empty();
        if residuals.is_empty() {
            return cb;
        }

        let trained_subs: Vec<Vec<f32>> = (0..PQ_M)
            .into_par_iter()
            .map(|m| {
                let (s, e) = PQ_RANGES[m];
                let d = e - s;
                let mut sub_cents = vec![0.0f32; PQ_K * d];
                let mut rng =
                    0x9E37_79B9_7F4A_7C15u64 ^ (m as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);

                for k in 0..PQ_K {
                    let idx = (xorshift64(&mut rng) as usize) % residuals.len();
                    sub_cents[k * d..(k + 1) * d].copy_from_slice(&residuals[idx][s..e]);
                }

                let mut sums = vec![0.0f32; PQ_K * d];
                let mut counts = vec![0u32; PQ_K];
                let mut c_soa = vec![[0.0f32; PQ_K]; d];
                let mut hn = [0.0f32; PQ_K];

                for _ in 0..iters {
                    hn.fill(0.0);
                    for k in 0..PQ_K {
                        let mut norm2 = 0.0f32;
                        for j in 0..d {
                            let c = sub_cents[k * d + j];
                            c_soa[j][k] = c;
                            norm2 += c * c;
                        }
                        hn[k] = 0.5 * norm2;
                    }
                    sums.fill(0.0);
                    counts.fill(0);

                    for r in residuals {
                        let slice = &r[s..e];
                        let mut scores = hn;
                        for j in 0..d {
                            let qj = slice[j];
                            let cj = &c_soa[j];
                            for k in 0..PQ_K {
                                scores[k] -= qj * cj[k];
                            }
                        }
                        let best_k = usize::from(argmin_256(&scores));
                        counts[best_k] += 1;
                        let acc = &mut sums[best_k * d..(best_k + 1) * d];
                        for j in 0..d {
                            acc[j] += slice[j];
                        }
                    }

                    for k in 0..PQ_K {
                        if counts[k] > 0 {
                            let inv = 1.0f32 / (counts[k] as f32);
                            for j in 0..d {
                                sub_cents[k * d + j] = sums[k * d + j] * inv;
                            }
                        } else {
                            let idx = (xorshift64(&mut rng) as usize) % residuals.len();
                            sub_cents[k * d..(k + 1) * d].copy_from_slice(&residuals[idx][s..e]);
                        }
                    }
                }

                sub_cents
            })
            .collect();

        for (m, sub) in trained_subs.into_iter().enumerate() {
            let off = cb.subspace_offsets[m];
            cb.data[off..off + sub.len()].copy_from_slice(&sub);
        }
        cb.rebuild_soa();
        cb
    }

    #[inline]
    pub fn score_code(lut: &[[f32; PQ_K]; PQ_M], code: &[u8; PQ_M]) -> f32 {
        pq_unroll_score!(lut, code)
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        for &val in &self.data {
            w.write_all(&val.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut cb = Self::new_empty();
        let mut buf = vec![0u8; cb.data.len() * 4];
        r.read_exact(&mut buf)?;
        for (i, chunk) in buf.as_chunks::<4>().0.iter().enumerate() {
            cb.data[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        cb.rebuild_soa();
        Ok(cb)
    }
}

#[inline]
fn argmin_256(scores: &[f32; PQ_K]) -> u8 {
    let mut min_vals = [f32::INFINITY; 8];
    let mut min_idxs = [0u16; 8];
    for chunk in 0..32 {
        let base = chunk * 8;
        for lane in 0..8 {
            let v = scores[base + lane];
            if v < min_vals[lane] {
                min_vals[lane] = v;
                min_idxs[lane] = (base + lane) as u16;
            }
        }
    }
    let mut best_val = min_vals[0];
    let mut best_idx = min_idxs[0];
    for lane in 1..8 {
        if min_vals[lane] < best_val || (min_vals[lane] == best_val && min_idxs[lane] < best_idx) {
            best_val = min_vals[lane];
            best_idx = min_idxs[lane];
        }
    }
    best_idx as u8
}

impl VectorQuantizer for ResidualPqQuantizer {
    #[inline]
    fn encode_residual(&self, residual: &[f32; CLD_DIM]) -> [u8; PQ_M] {
        let mut code = [0u8; PQ_M];
        for (slot, &(m, s)) in SUB4_MAP.iter().enumerate() {
            let q0 = residual[s];
            let q1 = residual[s + 1];
            let q2 = residual[s + 2];
            let q3 = residual[s + 3];
            let c0 = &self.sub4[slot][0];
            let c1 = &self.sub4[slot][1];
            let c2 = &self.sub4[slot][2];
            let c3 = &self.sub4[slot][3];
            let hn = &self.half_norms[m];
            let mut scores = [0.0f32; PQ_K];
            for k in 0..PQ_K {
                scores[k] = hn[k] - (q0 * c0[k] + q1 * c1[k] + q2 * c2[k] + q3 * c3[k]);
            }
            code[m] = argmin_256(&scores);
        }

        let q0 = residual[16];
        let q1 = residual[17];
        let q2 = residual[18];
        let q3 = residual[19];
        let q4 = residual[20];
        let hn4 = &self.half_norms[4];
        let mut scores4 = [0.0f32; PQ_K];
        for k in 0..PQ_K {
            scores4[k] = hn4[k]
                - (q0 * self.sub5[0][k]
                    + q1 * self.sub5[1][k]
                    + q2 * self.sub5[2][k]
                    + q3 * self.sub5[3][k]
                    + q4 * self.sub5[4][k]);
        }
        code[4] = argmin_256(&scores4);

        code
    }

    #[inline]
    fn build_adc_lut(&self, query_residual: &[f32; CLD_DIM]) -> [[f32; PQ_K]; PQ_M] {
        let mut lut = [[0.0f32; PQ_K]; PQ_M];
        for (slot, &(m, s)) in SUB4_MAP.iter().enumerate() {
            let q0 = query_residual[s];
            let q1 = query_residual[s + 1];
            let q2 = query_residual[s + 2];
            let q3 = query_residual[s + 3];
            let c0 = &self.sub4[slot][0];
            let c1 = &self.sub4[slot][1];
            let c2 = &self.sub4[slot][2];
            let c3 = &self.sub4[slot][3];
            let out = &mut lut[m];
            for k in 0..PQ_K {
                let d0 = q0 - c0[k];
                let d1 = q1 - c1[k];
                let d2 = q2 - c2[k];
                let d3 = q3 - c3[k];
                out[k] = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }

        let q0 = query_residual[16];
        let q1 = query_residual[17];
        let q2 = query_residual[18];
        let q3 = query_residual[19];
        let q4 = query_residual[20];
        let out4 = &mut lut[4];
        for k in 0..PQ_K {
            let d0 = q0 - self.sub5[0][k];
            let d1 = q1 - self.sub5[1][k];
            let d2 = q2 - self.sub5[2][k];
            let d3 = q3 - self.sub5[3][k];
            let d4 = q4 - self.sub5[4][k];
            out4[k] = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4;
        }

        lut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_span_record_roundtrip() {
        let mut vec = [16u8; CLD_DIM];
        vec[0] = 45;
        vec[21] = 28;
        vec[27] = 37;
        let cld = ColorLayoutVector::new(vec);
        let rec = SpanRecord::encode(&cld, FileIndex::new(123_456), 3600.25, 3602.75);
        let dec = SpanRecord::decode(&rec);
        assert_eq!(*dec.vector(), cld);
        assert_eq!(dec.file_idx().get(), 123_456);
        assert!((dec.from_sec() - 3600.25).abs() < 0.02);
        assert!((dec.to_sec() - 3602.75).abs() < 0.15);
    }

    #[test]
    fn test_residual_pq_soa_matches_naive() {
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut residuals = Vec::with_capacity(512);
        for _ in 0..512 {
            let mut r = [0.0f32; CLD_DIM];
            for slot in &mut r {
                let v = (xorshift64(&mut rng) % 200) as i32 - 100;
                *slot = (v as f32) * 0.1;
            }
            residuals.push(r);
        }

        let quantizer = ResidualPqQuantizer::train(&residuals, 4);
        let q = residuals[0];

        let mut naive_lut = [[0.0f32; PQ_K]; PQ_M];
        let mut naive_code = [0u8; PQ_M];
        for m in 0..PQ_M {
            let (s, e) = PQ_RANGES[m];
            let d = e - s;
            let off = quantizer.subspace_offsets[m];
            let mut best_k = 0usize;
            let mut best_dist = f32::INFINITY;
            for k in 0..PQ_K {
                let c = &quantizer.data[off + k * d..off + (k + 1) * d];
                let mut dist = 0.0f32;
                for j in 0..d {
                    let diff = q[s + j] - c[j];
                    dist += diff * diff;
                }
                naive_lut[m][k] = dist;
                if dist < best_dist {
                    best_dist = dist;
                    best_k = k;
                }
            }
            naive_code[m] = best_k as u8;
        }

        let soa_code = quantizer.encode_residual(&q);
        let soa_lut = quantizer.build_adc_lut(&q);
        assert_eq!(soa_code, naive_code);
        for m in 0..PQ_M {
            for k in 0..PQ_K {
                assert!((soa_lut[m][k] - naive_lut[m][k]).abs() < 1e-5);
            }
        }
    }
}

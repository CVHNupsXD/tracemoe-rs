use crate::cld::{
    l2_squared_cld_i16, l2_squared_cld_pds, l2_squared_u32, permute_cld_i16, CLD_DIM,
};
use crate::dedup::EpsilonSpanDeduplicator;
use crate::define_config_builder;
use crate::domain::{AnilistId, ColorLayoutVector, FileId, FileIndex, RawFrame};
use crate::tmidx::{
    xorshift64, FileEntry, IndexManifest, ResidualPqQuantizer, SpanRecord, PQ_M, SPAN_RECORD_BYTES,
};
use crate::traits::{CentroidAssigner, FrameDeduplicator, FrameParser, VectorQuantizer};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;
use thiserror::Error;
use zstd::stream::raw::{Decoder as RawZstdDecoder, Operation as _};

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const MAX_SUPER_CLUSTERS: usize = 128;
const RADIX_RECORD_BYTES: usize = 2 + PQ_M + SPAN_RECORD_BYTES;

#[derive(Debug, Error)]
pub enum IngestError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("COPY public.files header not found in dump")]
    CopyHeaderNotFound,
    #[error("missing required column '{0}' in COPY public.files")]
    MissingColumn(&'static str),
    #[error("no valid frames extracted from dump")]
    EmptyCorpus,
}

define_config_builder! {
    /// Configuration for `TmidxBuilder`.
    pub struct BuildConfig -> BuildConfigBuilder {
        dedup_l2: u32 = 4,
        dedup_window_sec: f32 = 2.0,
        min_ac_energy: u32 = 15,
        ivf_k: usize = 16384,
        sample_size: usize = 300_000,
        max_files: Option<usize> = None,
        assign_probes: usize = 6,
    }
}

type Pass1Output = (Vec<FileEntry>, u64, u64, Vec<[u8; CLD_DIM]>);

struct ColumnMap {
    id: usize,
    anilist_id: usize,
    episode_start: Option<usize>,
    episode_end: Option<usize>,
    path: usize,
    duration: Option<usize>,
    color_layout: usize,
}

/// Lookup-table-accelerated PostgreSQL `\x...` hex bytea decoder.
struct PgHexByteaDecoder;

impl PgHexByteaDecoder {
    const HEX_LUT: [u8; 256] = {
        let mut lut = [0xFFu8; 256];
        let mut i = b'0' as usize;
        while i <= b'9' as usize {
            lut[i] = (i - b'0' as usize) as u8;
            i += 1;
        }
        let mut i = b'a' as usize;
        while i <= b'f' as usize {
            lut[i] = (i - b'a' as usize + 10) as u8;
            i += 1;
        }
        let mut i = b'A' as usize;
        while i <= b'F' as usize {
            lut[i] = (i - b'A' as usize + 10) as u8;
            i += 1;
        }
        lut
    };

    #[inline]
    fn decode_into(&self, raw_field: &[u8], out: &mut Vec<u8>) -> bool {
        let hex = if let Some(rest) = raw_field.strip_prefix(b"\\\\x") {
            rest
        } else if let Some(rest) = raw_field.strip_prefix(b"\\x") {
            rest
        } else {
            return false;
        };

        if hex.len() % 2 != 0 {
            return false;
        }

        out.clear();
        out.reserve(hex.len() / 2);
        let (chunks8, rem) = hex.as_chunks::<8>();
        for c in chunks8 {
            let h0 = Self::HEX_LUT[usize::from(c[0])];
            let l0 = Self::HEX_LUT[usize::from(c[1])];
            let h1 = Self::HEX_LUT[usize::from(c[2])];
            let l1 = Self::HEX_LUT[usize::from(c[3])];
            let h2 = Self::HEX_LUT[usize::from(c[4])];
            let l2 = Self::HEX_LUT[usize::from(c[5])];
            let h3 = Self::HEX_LUT[usize::from(c[6])];
            let l3 = Self::HEX_LUT[usize::from(c[7])];
            if (h0 | l0 | h1 | l1 | h2 | l2 | h3 | l3) & 0xF0 != 0 {
                return false;
            }
            out.extend_from_slice(&[
                (h0 << 4) | l0,
                (h1 << 4) | l1,
                (h2 << 4) | l2,
                (h3 << 4) | l3,
            ]);
        }
        for pair in rem.as_chunks::<2>().0 {
            let hi = Self::HEX_LUT[usize::from(pair[0])];
            let lo = Self::HEX_LUT[usize::from(pair[1])];
            if (hi | lo) & 0xF0 != 0 {
                return false;
            }
            out.push((hi << 4) | lo);
        }
        true
    }
}

/// Zero-allocation finite-state-machine parser for `[{"time":..., "vector":[...]}]`.
struct ColorLayoutJsonParser;

impl ColorLayoutJsonParser {
    #[inline]
    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    }

    fn skip_string(b: &[u8], i: &mut usize) -> bool {
        if *i >= b.len() || b[*i] != b'"' {
            return false;
        }
        *i += 1;
        while *i < b.len() {
            match b[*i] {
                b'\\' => {
                    *i += 2;
                }
                b'"' => {
                    *i += 1;
                    return true;
                }
                _ => {
                    *i += 1;
                }
            }
        }
        false
    }

    fn skip_value(b: &[u8], i: &mut usize) -> bool {
        Self::skip_ws(b, i);
        if *i >= b.len() {
            return false;
        }
        match b[*i] {
            b'"' => Self::skip_string(b, i),
            b'{' => {
                *i += 1;
                Self::skip_ws(b, i);
                if *i < b.len() && b[*i] == b'}' {
                    *i += 1;
                    return true;
                }
                loop {
                    Self::skip_ws(b, i);
                    if !Self::skip_string(b, i) {
                        return false;
                    }
                    Self::skip_ws(b, i);
                    if *i >= b.len() || b[*i] != b':' {
                        return false;
                    }
                    *i += 1;
                    if !Self::skip_value(b, i) {
                        return false;
                    }
                    Self::skip_ws(b, i);
                    if *i >= b.len() {
                        return false;
                    }
                    if b[*i] == b',' {
                        *i += 1;
                    } else if b[*i] == b'}' {
                        *i += 1;
                        return true;
                    } else {
                        return false;
                    }
                }
            }
            b'[' => {
                *i += 1;
                Self::skip_ws(b, i);
                if *i < b.len() && b[*i] == b']' {
                    *i += 1;
                    return true;
                }
                loop {
                    if !Self::skip_value(b, i) {
                        return false;
                    }
                    Self::skip_ws(b, i);
                    if *i >= b.len() {
                        return false;
                    }
                    if b[*i] == b',' {
                        *i += 1;
                    } else if b[*i] == b']' {
                        *i += 1;
                        return true;
                    } else {
                        return false;
                    }
                }
            }
            _ => {
                let start = *i;
                while *i < b.len()
                    && !b[*i].is_ascii_whitespace()
                    && !matches!(b[*i], b',' | b'}' | b']')
                {
                    *i += 1;
                }
                *i > start
            }
        }
    }

    #[inline]
    fn parse_f32_token(b: &[u8], i: &mut usize) -> Option<f32> {
        Self::skip_ws(b, i);
        let start = *i;
        let mut int_part: u64 = 0;
        let mut frac_part: u64 = 0;
        let mut frac_div: f64 = 1.0;
        let mut seen_dot = false;
        let mut digits = 0usize;
        let mut fallback = false;

        while *i < b.len() {
            let c = b[*i];
            match c {
                b'0'..=b'9' => {
                    digits += 1;
                    if digits > 15 {
                        fallback = true;
                    }
                    if !fallback {
                        let d = u64::from(c - b'0');
                        if seen_dot {
                            frac_part = frac_part * 10 + d;
                            frac_div *= 10.0;
                        } else {
                            int_part = int_part * 10 + d;
                        }
                    }
                    *i += 1;
                }
                b'.' if !seen_dot => {
                    seen_dot = true;
                    *i += 1;
                }
                b'-' | b'+' | b'e' | b'E' => {
                    fallback = true;
                    *i += 1;
                }
                _ => break,
            }
        }

        if *i == start {
            return None;
        }
        if fallback {
            std::str::from_utf8(&b[start..*i]).ok()?.parse::<f32>().ok()
        } else {
            Some(((int_part as f64) + (frac_part as f64) / frac_div) as f32)
        }
    }

    #[inline]
    fn parse_vector_array(b: &[u8], i: &mut usize) -> Option<Option<[u8; CLD_DIM]>> {
        Self::skip_ws(b, i);
        if *i >= b.len() || b[*i] != b'[' {
            return None;
        }
        *i += 1;

        // Fast path for compact 1- or 2-digit CLD arrays (no whitespace)
        let fast_start = *i;
        if fast_start < b.len() && b[fast_start].is_ascii_digit() {
            let mut vec = [0u8; CLD_DIM];
            let mut idx = fast_start;
            let mut ok = true;
            for pos in 0..CLD_DIM {
                if idx >= b.len() || !b[idx].is_ascii_digit() {
                    ok = false;
                    break;
                }
                let mut val = b[idx] - b'0';
                idx += 1;
                if idx < b.len() && b[idx].is_ascii_digit() {
                    val = val * 10 + (b[idx] - b'0');
                    idx += 1;
                    if idx < b.len() && b[idx].is_ascii_digit() {
                        ok = false;
                        break;
                    }
                }
                vec[pos] = val;
                let expected = if pos + 1 == CLD_DIM { b']' } else { b',' };
                if idx >= b.len() || b[idx] != expected {
                    ok = false;
                    break;
                }
                idx += 1;
            }
            if ok {
                *i = idx;
                return Some(Some(vec));
            }
        }

        Self::skip_ws(b, i);
        if *i < b.len() && b[*i] == b']' {
            *i += 1;
            return Some(None);
        }

        let mut vec = [0u8; CLD_DIM];
        let mut count = 0usize;
        let mut valid_len = true;

        loop {
            Self::skip_ws(b, i);
            let mut val: u16 = 0;
            let mut has_digit = false;
            while *i < b.len() && b[*i].is_ascii_digit() {
                has_digit = true;
                val = val
                    .saturating_mul(10)
                    .saturating_add(u16::from(b[*i] - b'0'));
                *i += 1;
            }
            if !has_digit || val > 255 {
                return None;
            }
            if count < CLD_DIM {
                vec[count] = val as u8;
            } else {
                valid_len = false;
            }
            count += 1;

            Self::skip_ws(b, i);
            if *i >= b.len() {
                return None;
            }
            if b[*i] == b',' {
                *i += 1;
            } else if b[*i] == b']' {
                *i += 1;
                break;
            } else {
                return None;
            }
        }

        if valid_len && count == CLD_DIM {
            Some(Some(vec))
        } else {
            Some(None)
        }
    }
}

impl ColorLayoutJsonParser {
    fn parse_and_dedup_into(
        &self,
        b: &[u8],
        dedup: &EpsilonSpanDeduplicator,
        frames_fallback: &mut Vec<RawFrame>,
        spans_out: &mut Vec<crate::domain::FrameSpan>,
    ) -> Option<u64> {
        spans_out.clear();
        let mut i = 0usize;
        Self::skip_ws(b, &mut i);
        if i >= b.len() || b[i] != b'[' {
            return None;
        }
        i += 1;
        Self::skip_ws(b, &mut i);
        if i < b.len() && b[i] == b']' {
            return Some(0);
        }

        let mut prev_time = f32::NEG_INFINITY;
        let mut raw_cnt = 0u64;

        loop {
            Self::skip_ws(b, &mut i);
            if i >= b.len() || b[i] != b'{' {
                return None;
            }
            i += 1;

            let mut time_opt: Option<f32> = None;
            let mut vec_opt: Option<[u8; CLD_DIM]> = None;

            Self::skip_ws(b, &mut i);
            if i < b.len() && b[i] == b'}' {
                i += 1;
            } else {
                loop {
                    Self::skip_ws(b, &mut i);
                    if i >= b.len() || b[i] != b'"' {
                        return None;
                    }
                    let key_start = i + 1;
                    if !Self::skip_string(b, &mut i) {
                        return None;
                    }
                    let key = &b[key_start..i - 1];
                    Self::skip_ws(b, &mut i);
                    if i >= b.len() || b[i] != b':' {
                        return None;
                    }
                    i += 1;

                    if key == b"time" {
                        let t = Self::parse_f32_token(b, &mut i)?;
                        time_opt = Some(t);
                    } else if key == b"vector" {
                        let v = Self::parse_vector_array(b, &mut i)?;
                        vec_opt = v;
                    } else if !Self::skip_value(b, &mut i) {
                        return None;
                    }

                    Self::skip_ws(b, &mut i);
                    if i >= b.len() {
                        return None;
                    }
                    if b[i] == b',' {
                        i += 1;
                    } else if b[i] == b'}' {
                        i += 1;
                        break;
                    } else {
                        return None;
                    }
                }
            }

            if let (Some(t), Some(v)) = (time_opt, vec_opt) {
                if t < prev_time {
                    if !self.parse_frames(b, frames_fallback) {
                        return None;
                    }
                    let cnt = frames_fallback.len() as u64;
                    frames_fallback.sort_unstable_by(|a, b| a.time().total_cmp(&b.time()));
                    dedup.deduplicate_into(frames_fallback, spans_out);
                    return Some(cnt);
                }
                prev_time = t;
                raw_cnt += 1;
                dedup.push_online(t, ColorLayoutVector::new(v), spans_out);
            }

            Self::skip_ws(b, &mut i);
            if i >= b.len() {
                return None;
            }
            if b[i] == b',' {
                i += 1;
            } else if b[i] == b']' {
                return Some(raw_cnt);
            } else {
                return None;
            }
        }
    }
}

impl FrameParser for ColorLayoutJsonParser {
    fn parse_frames(&self, b: &[u8], out: &mut Vec<RawFrame>) -> bool {
        out.clear();
        let mut i = 0usize;
        Self::skip_ws(b, &mut i);
        if i >= b.len() || b[i] != b'[' {
            return false;
        }
        i += 1;
        Self::skip_ws(b, &mut i);
        if i < b.len() && b[i] == b']' {
            return true;
        }

        loop {
            Self::skip_ws(b, &mut i);
            if i >= b.len() || b[i] != b'{' {
                return false;
            }
            i += 1;

            let mut time_opt: Option<f32> = None;
            let mut vec_opt: Option<[u8; CLD_DIM]> = None;

            Self::skip_ws(b, &mut i);
            if i < b.len() && b[i] == b'}' {
                i += 1;
            } else {
                loop {
                    Self::skip_ws(b, &mut i);
                    if i >= b.len() || b[i] != b'"' {
                        return false;
                    }
                    let key_start = i + 1;
                    if !Self::skip_string(b, &mut i) {
                        return false;
                    }
                    let key = &b[key_start..i - 1];
                    Self::skip_ws(b, &mut i);
                    if i >= b.len() || b[i] != b':' {
                        return false;
                    }
                    i += 1;

                    if key == b"time" {
                        let Some(t) = Self::parse_f32_token(b, &mut i) else {
                            return false;
                        };
                        time_opt = Some(t);
                    } else if key == b"vector" {
                        let Some(v) = Self::parse_vector_array(b, &mut i) else {
                            return false;
                        };
                        vec_opt = v;
                    } else if !Self::skip_value(b, &mut i) {
                        return false;
                    }

                    Self::skip_ws(b, &mut i);
                    if i >= b.len() {
                        return false;
                    }
                    if b[i] == b',' {
                        i += 1;
                    } else if b[i] == b'}' {
                        i += 1;
                        break;
                    } else {
                        return false;
                    }
                }
            }

            if let (Some(t), Some(v)) = (time_opt, vec_opt) {
                out.push(RawFrame::new(t, ColorLayoutVector::new(v)));
            }

            Self::skip_ws(b, &mut i);
            if i >= b.len() {
                return false;
            }
            if b[i] == b',' {
                i += 1;
            } else {
                return b[i] == b']';
            }
        }
    }
}

/// Reusable zstd frame decompressor avoiding per-file `DCtx` & output `Vec` allocations.
struct ReusableZstdDecompressor {
    dec: Option<RawZstdDecoder<'static>>,
    buf: Vec<u8>,
}

impl ReusableZstdDecompressor {
    fn new() -> Self {
        Self {
            dec: RawZstdDecoder::new().ok(),
            buf: vec![0u8; 256 * 1024],
        }
    }

    fn decompress<'a>(&'a mut self, src: &'a [u8]) -> Option<&'a [u8]> {
        if src.len() < 4 || src[..4] != ZSTD_MAGIC {
            return Some(src);
        }
        if self.dec.is_none() {
            self.dec = RawZstdDecoder::new().ok();
        }
        let dec = self.dec.as_mut()?;
        dec.reinit().ok()?;
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        loop {
            if self.buf.len() - out_pos < 65_536 {
                let new_len = self.buf.len().saturating_mul(2).max(out_pos + 65_536);
                self.buf.resize(new_len, 0);
            }
            let status = dec
                .run_on_buffers(&src[in_pos..], &mut self.buf[out_pos..])
                .ok()?;
            in_pos += status.bytes_read;
            out_pos += status.bytes_written;

            if status.remaining == 0 {
                if in_pos >= src.len() {
                    break;
                }
                dec.reinit().ok()?;
            } else if status.bytes_read == 0 && status.bytes_written == 0 {
                return None;
            }
        }
        Some(&self.buf[..out_pos])
    }
}

struct RowBatch {
    buf: Vec<u8>,
    ranges: Vec<(usize, usize)>,
}

impl RowBatch {
    fn with_capacity() -> Self {
        Self {
            buf: Vec::with_capacity(8 * 1024 * 1024),
            ranges: Vec::with_capacity(64),
        }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.ranges.clear();
    }

    fn len(&self) -> usize {
        self.ranges.len()
    }

    fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

struct RowWorkerScratch {
    hex_buf: Vec<u8>,
    zstd: ReusableZstdDecompressor,
    frames_buf: Vec<RawFrame>,
    spans_buf: Vec<crate::domain::FrameSpan>,
}

impl RowWorkerScratch {
    fn new() -> Self {
        Self {
            hex_buf: Vec::with_capacity(128 * 1024),
            zstd: ReusableZstdDecompressor::new(),
            frames_buf: Vec::with_capacity(2048),
            spans_buf: Vec::with_capacity(1024),
        }
    }
}

/// Li's Algorithm L reservoir sampler (`O(k * ln(N / k))` RNG calls).
struct ReservoirSampler {
    items: Vec<[u8; CLD_DIM]>,
    cap: usize,
    rng: u64,
    w: f64,
    skip: usize,
}

impl ReservoirSampler {
    fn new(cap: usize, seed: u64) -> Self {
        let mut rng = seed;
        let w = if cap > 0 {
            let u = Self::next_unit(&mut rng);
            (u.ln() / (cap as f64)).exp()
        } else {
            0.0
        };
        let skip = if cap > 0 {
            Self::next_skip(&mut rng, w)
        } else {
            usize::MAX
        };
        Self {
            items: Vec::with_capacity(cap.min(100_000)),
            cap,
            rng,
            w,
            skip,
        }
    }

    #[inline]
    fn next_unit(rng: &mut u64) -> f64 {
        let v = xorshift64(rng) >> 11;
        ((v as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_skip(rng: &mut u64, w: f64) -> usize {
        let u = Self::next_unit(rng);
        let denom = (1.0 - w).ln();
        if denom >= 0.0 {
            return 0;
        }
        (u.ln() / denom).floor().max(0.0) as usize
    }

    fn process_encoded_spans(&mut self, encoded: &[u8]) {
        if self.cap == 0 {
            return;
        }
        let mut idx = 0usize;
        let total = encoded.len() / SPAN_RECORD_BYTES;

        while self.items.len() < self.cap && idx < total {
            let rec_bytes = &encoded[idx * SPAN_RECORD_BYTES..(idx + 1) * SPAN_RECORD_BYTES];
            let mut arr = [0u8; SPAN_RECORD_BYTES];
            arr.copy_from_slice(rec_bytes);
            self.items
                .push(*SpanRecord::decode(&arr).vector().as_array());
            idx += 1;
        }

        while idx < total {
            let rem = total - idx;
            if self.skip >= rem {
                self.skip -= rem;
                break;
            }
            idx += self.skip;
            let rec_bytes = &encoded[idx * SPAN_RECORD_BYTES..(idx + 1) * SPAN_RECORD_BYTES];
            let mut arr = [0u8; SPAN_RECORD_BYTES];
            arr.copy_from_slice(rec_bytes);
            let slot = (xorshift64(&mut self.rng) as usize) % self.cap;
            self.items[slot] = *SpanRecord::decode(&arr).vector().as_array();

            let u = Self::next_unit(&mut self.rng);
            self.w *= (u.ln() / (self.cap as f64)).exp();
            self.skip = Self::next_skip(&mut self.rng, self.w);
            idx += 1;
        }
    }

    fn into_vec(self) -> Vec<[u8; CLD_DIM]> {
        self.items
    }
}

/// Two-level hierarchical IVF centroid model with super-cluster radii for fast/exact assignment.
struct HierarchicalIvfModel {
    centroids: Vec<[u8; CLD_DIM]>,
    perm_centroids: Vec<[i16; CLD_DIM]>,
    super_centroids: Vec<[u8; CLD_DIM]>,
    perm_super_centroids: Vec<[i16; CLD_DIM]>,
    super_offsets: Vec<usize>,
    super_radii: Vec<f32>,
    member_radii: Vec<f32>,
}

struct HierarchicalIvfTrainer;

impl HierarchicalIvfTrainer {
    fn train(&self, sample: &[[u8; CLD_DIM]], k_eff: usize, iters: usize) -> HierarchicalIvfModel {
        let k = k_eff.max(1);
        if sample.is_empty() {
            let centroids = vec![[16u8; CLD_DIM]; k];
            let perm_centroids = centroids.iter().map(permute_cld_i16).collect();
            let super_centroids = vec![[16u8; CLD_DIM]];
            let perm_super_centroids = super_centroids.iter().map(permute_cld_i16).collect();
            return HierarchicalIvfModel {
                centroids,
                perm_centroids,
                super_centroids,
                perm_super_centroids,
                super_offsets: vec![0, k],
                super_radii: vec![0.0],
                member_radii: vec![0.0; k],
            };
        }

        let num_super = if k <= MAX_SUPER_CLUSTERS {
            1
        } else {
            (k / 128).clamp(2, MAX_SUPER_CLUSTERS)
        };

        if num_super == 1 {
            let cents = train_flat_kmeans(sample, k, iters, 0x243F_6A88_85A3_08D3);
            let mut super_c = [0u8; CLD_DIM];
            let mut sums = [0u64; CLD_DIM];
            for c in &cents {
                for d in 0..CLD_DIM {
                    sums[d] += u64::from(c[d]);
                }
            }
            for d in 0..CLD_DIM {
                super_c[d] = (sums[d] / (cents.len() as u64)) as u8;
            }
            let mut paired: Vec<(f32, [u8; CLD_DIM])> = cents
                .into_iter()
                .map(|c| ((l2_squared_u32(&c, &super_c).get() as f32).sqrt(), c))
                .collect();
            paired.sort_by(|a, b| a.0.total_cmp(&b.0));
            let max_r = paired.last().map_or(0.0, |p| p.0);
            let member_radii = paired.iter().map(|p| p.0).collect();
            let centroids: Vec<[u8; CLD_DIM]> = paired.into_iter().map(|p| p.1).collect();
            let perm_centroids = centroids.iter().map(permute_cld_i16).collect();
            let super_centroids = vec![super_c];
            let perm_super_centroids = vec![permute_cld_i16(&super_c)];
            return HierarchicalIvfModel {
                centroids,
                perm_centroids,
                super_centroids,
                perm_super_centroids,
                super_offsets: vec![0, k],
                super_radii: vec![max_r],
                member_radii,
            };
        }

        let super_centroids = train_flat_kmeans(sample, num_super, 10, 0x243F_6A88_85A3_08D3);
        let perm_super_centroids: Vec<[i16; CLD_DIM]> =
            super_centroids.iter().map(permute_cld_i16).collect();
        let assignments: Vec<usize> = sample
            .par_iter()
            .map(|v| {
                let pv = permute_cld_i16(v);
                let mut best_id = 0usize;
                let mut best_dist = u32::MAX;
                for (cid, pc) in perm_super_centroids.iter().enumerate() {
                    let d = l2_squared_cld_pds(&pv, pc, best_dist);
                    if d < best_dist {
                        best_dist = d;
                        best_id = cid;
                    }
                }
                best_id
            })
            .collect();

        let mut buckets: Vec<Vec<[u8; CLD_DIM]>> = vec![Vec::new(); num_super];
        for (v, cid) in sample.iter().zip(assignments) {
            buckets[cid].push(*v);
        }

        let mut sub_k = vec![1usize; num_super];
        let mut assigned_k = num_super;
        if k > num_super {
            let rem = k - num_super;
            let total_s = sample.len().max(1);
            for s in 0..num_super {
                let extra = (buckets[s].len() * rem) / total_s;
                sub_k[s] += extra;
                assigned_k += extra;
            }
            let mut order: Vec<usize> = (0..num_super).collect();
            order.sort_unstable_by(|&a, &b| buckets[b].len().cmp(&buckets[a].len()));
            let mut oi = 0usize;
            while assigned_k < k {
                sub_k[order[oi % num_super]] += 1;
                assigned_k += 1;
                oi += 1;
            }
            while assigned_k > k {
                let idx = order[oi % num_super];
                if sub_k[idx] > 1 {
                    sub_k[idx] -= 1;
                    assigned_k -= 1;
                }
                oi += 1;
            }
        }

        let trained_subs: Vec<Vec<[u8; CLD_DIM]>> = (0..num_super)
            .into_par_iter()
            .map(|s| {
                let seed =
                    0x9E37_79B9_7F4A_7C15u64 ^ ((s as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                if buckets[s].is_empty() {
                    vec![super_centroids[s]; sub_k[s]]
                } else {
                    train_flat_kmeans(&buckets[s], sub_k[s], iters, seed)
                }
            })
            .collect();

        let mut centroids = Vec::with_capacity(k);
        let mut super_offsets = Vec::with_capacity(num_super + 1);
        let mut super_radii = Vec::with_capacity(num_super);
        let mut member_radii = Vec::with_capacity(k);
        super_offsets.push(0);

        for (s, sub_cents) in trained_subs.into_iter().enumerate() {
            let sc = &super_centroids[s];
            let mut paired: Vec<(f32, [u8; CLD_DIM])> = sub_cents
                .into_iter()
                .map(|c| ((l2_squared_u32(&c, sc).get() as f32).sqrt(), c))
                .collect();
            paired.sort_by(|a, b| a.0.total_cmp(&b.0));
            let max_r = paired.last().map_or(0.0, |p| p.0);
            super_radii.push(max_r);
            for (r, c) in paired {
                member_radii.push(r);
                centroids.push(c);
            }
            super_offsets.push(centroids.len());
        }

        let perm_centroids = centroids.iter().map(permute_cld_i16).collect();
        HierarchicalIvfModel {
            centroids,
            perm_centroids,
            super_centroids,
            perm_super_centroids,
            super_offsets,
            super_radii,
            member_radii,
        }
    }
}

/// Fast approximate hierarchical assigner probing the top `probe_super` super-clusters.
struct HierarchicalProbeAssigner<'a> {
    model: &'a HierarchicalIvfModel,
    probe_super: usize,
}

impl CentroidAssigner for HierarchicalProbeAssigner<'_> {
    #[inline]
    fn nearest(&self, v: &[u8; CLD_DIM]) -> usize {
        let q_perm = permute_cld_i16(v);
        let num_super = self.model.super_centroids.len();
        if num_super <= self.probe_super {
            let mut best_cid = 0usize;
            let mut best_dist = u32::MAX;
            for (cid, pc) in self.model.perm_centroids.iter().enumerate() {
                let d = l2_squared_cld_pds(&q_perm, pc, best_dist);
                if d < best_dist {
                    best_dist = d;
                    best_cid = cid;
                }
            }
            return best_cid;
        }

        let mut super_dists = [(u32::MAX, 0usize); MAX_SUPER_CLUSTERS];
        for (s, psc) in self.model.perm_super_centroids.iter().enumerate() {
            super_dists[s] = (l2_squared_cld_i16(&q_perm, psc), s);
        }

        let probes = self.probe_super.min(num_super);
        for i in 0..probes {
            let mut min_idx = i;
            for j in (i + 1)..num_super {
                if super_dists[j].0 < super_dists[min_idx].0 {
                    min_idx = j;
                }
            }
            super_dists.swap(i, min_idx);
        }

        let mut best_cid = 0usize;
        let mut best_dist = u32::MAX;
        for &(_, s) in &super_dists[..probes] {
            let start = self.model.super_offsets[s];
            let end = self.model.super_offsets[s + 1];
            for cid in start..end {
                let d = l2_squared_cld_pds(&q_perm, &self.model.perm_centroids[cid], best_dist);
                if d < best_dist {
                    best_dist = d;
                    best_cid = cid;
                }
            }
        }
        best_cid
    }

    fn num_centroids(&self) -> usize {
        self.model.centroids.len()
    }
}

/// Exact triangle-inequality + annular-pruned assigner (100% identical to brute force).
struct ExactAnnularAssigner<'a> {
    model: &'a HierarchicalIvfModel,
}

impl CentroidAssigner for ExactAnnularAssigner<'_> {
    #[inline]
    fn nearest(&self, v: &[u8; CLD_DIM]) -> usize {
        let q_perm = permute_cld_i16(v);
        let num_super = self.model.super_centroids.len();
        let mut order = [(0.0f32, 0.0f32, 0usize); MAX_SUPER_CLUSTERS];
        for (s, psc) in self.model.perm_super_centroids.iter().enumerate() {
            let d_s = (l2_squared_cld_i16(&q_perm, psc) as f32).sqrt();
            let lb_s = (d_s - self.model.super_radii[s]).max(0.0);
            order[s] = (lb_s, d_s, s);
        }
        order[..num_super].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let mut best_cid = 0usize;
        let mut best_dist_sq = u32::MAX;
        let mut best_r = f32::INFINITY;

        for &(lb_s, d_s, s) in &order[..num_super] {
            if lb_s >= best_r {
                break;
            }
            let start = self.model.super_offsets[s];
            let end = self.model.super_offsets[s + 1];
            let mut max_r = d_s + best_r;
            let mut min_r = d_s - best_r;
            for cid in start..end {
                let r_c = self.model.member_radii[cid];
                if r_c > max_r {
                    break;
                }
                if r_c < min_r {
                    continue;
                }
                let d_sq =
                    l2_squared_cld_pds(&q_perm, &self.model.perm_centroids[cid], best_dist_sq);
                if d_sq < best_dist_sq {
                    best_dist_sq = d_sq;
                    best_cid = cid;
                    best_r = (d_sq as f32).sqrt();
                    max_r = d_s + best_r;
                    min_r = d_s - best_r;
                }
            }
        }
        best_cid
    }

    fn num_centroids(&self) -> usize {
        self.model.centroids.len()
    }
}

/// Fused Pass 3 + Pass 4 two-level out-of-core radix partitioner and sequential index writer.
struct RadixBucketScatterer;

impl RadixBucketScatterer {
    #[allow(clippy::too_many_arguments)]
    fn partition_and_write(
        &self,
        out_dir: &Path,
        spans_tmp_path: &Path,
        files: &[FileEntry],
        centroids: &[[u8; CLD_DIM]],
        quantizer: &ResidualPqQuantizer,
        assigner: &dyn CentroidAssigner,
        span_count: u64,
        t_start: Instant,
    ) -> Result<(), IngestError> {
        let k_eff = centroids.len();
        let num_parts = k_eff.clamp(1, 128);
        let buckets_per_part = k_eff.div_ceil(num_parts);

        let part_paths: Vec<_> = (0..num_parts)
            .map(|p| out_dir.join(format!("part_{p:03}.tmp")))
            .collect();
        let part_writers: Vec<BufWriter<File>> = part_paths
            .iter()
            .map(|p| Ok(BufWriter::with_capacity(128 * 1024, File::create(p)?)))
            .collect::<Result<Vec<_>, io::Error>>()?;

        let mut bucket_counts = vec![0u64; k_eff];
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, File::open(spans_tmp_path)?);
        let chunk_records = 65_536usize;
        let mut buf = vec![0u8; chunk_records * SPAN_RECORD_BYTES];
        let mut processed = 0u64;
        let mut next_log = 16_000_000u64;
        let t_assign = Instant::now();

        type AssignBatch = Vec<(u8, [u8; RADIX_RECORD_BYTES])>;
        let (tx, rx) = mpsc::sync_channel::<AssignBatch>(2);
        let (rtx, rrx) = mpsc::sync_channel::<AssignBatch>(2);
        for _ in 0..2 {
            let _ = rtx.send(Vec::with_capacity(chunk_records));
        }

        let pass3_res: Result<(), IngestError> = std::thread::scope(|s| {
            let writer_handle = s.spawn(
                move || -> Result<(Vec<u64>, Vec<BufWriter<File>>), io::Error> {
                    let mut counts = vec![0u64; k_eff];
                    let mut writers = part_writers;
                    for mut batch in rx {
                        for &(part_id, ref rec) in &batch {
                            let p = usize::from(part_id);
                            let local_cid = usize::from(u16::from_le_bytes([rec[0], rec[1]]));
                            counts[p * buckets_per_part + local_cid] += 1;
                            writers[p].write_all(rec)?;
                        }
                        batch.clear();
                        let _ = rtx.send(batch);
                    }
                    for w in &mut writers {
                        w.flush()?;
                    }
                    Ok((counts, writers))
                },
            );

            while processed < span_count {
                let remaining = (span_count - processed) as usize;
                let take = remaining.min(chunk_records);
                let byte_len = take * SPAN_RECORD_BYTES;
                reader.read_exact(&mut buf[..byte_len])?;

                let mut out_batch = rrx.recv().unwrap_or_else(|_| Vec::with_capacity(take));
                out_batch.clear();
                buf[..byte_len]
                    .par_chunks_exact(SPAN_RECORD_BYTES)
                    .map(|chunk| {
                        let mut arr = [0u8; SPAN_RECORD_BYTES];
                        arr.copy_from_slice(chunk);
                        let dec = SpanRecord::decode(&arr);
                        let v = dec.vector().as_array();
                        let cid = assigner.nearest(v);
                        let res = compute_residual(v, &centroids[cid]);
                        let code = quantizer.encode_residual(&res);
                        let part_id = cid / buckets_per_part;
                        let local_cid = (cid - part_id * buckets_per_part) as u16;
                        let mut rec = [0u8; RADIX_RECORD_BYTES];
                        let lc_bytes = local_cid.to_le_bytes();
                        rec[0] = lc_bytes[0];
                        rec[1] = lc_bytes[1];
                        rec[2..2 + PQ_M].copy_from_slice(&code);
                        rec[2 + PQ_M..RADIX_RECORD_BYTES].copy_from_slice(chunk);
                        (part_id as u8, rec)
                    })
                    .collect_into_vec(&mut out_batch);

                if tx.send(out_batch).is_err() {
                    break;
                }

                processed += take as u64;
                if processed >= next_log {
                    let rate =
                        (processed as f64) / t_assign.elapsed().as_secs_f64().max(1e-6) / 1e6;
                    eprintln!(
                        "[assign] {processed}/{span_count} spans ({rate:.2} M spans/s) | {:.1}s",
                        t_start.elapsed().as_secs_f64()
                    );
                    next_log += 16_000_000;
                }
            }
            drop(tx);

            let (counts, writers) = writer_handle
                .join()
                .map_err(|_| io::Error::other("radix writer thread panicked"))??;
            bucket_counts = counts;
            drop(writers);
            Ok(())
        });
        pass3_res?;
        drop(reader);
        let _ = fs::remove_file(spans_tmp_path);

        let mut files_w = BufWriter::new(File::create(out_dir.join("files.bin"))?);
        FileEntry::write_all(files, &mut files_w)?;
        files_w.flush()?;

        let mut cent_w = BufWriter::new(File::create(out_dir.join("centroids.bin"))?);
        for c in centroids {
            cent_w.write_all(c)?;
        }
        cent_w.flush()?;

        let mut pq_w = BufWriter::new(File::create(out_dir.join("pq_codebooks.bin"))?);
        quantizer.write_to(&mut pq_w)?;
        pq_w.flush()?;

        let mut offsets = Vec::with_capacity(k_eff + 1);
        let mut acc = 0u64;
        offsets.push(0);
        for &cnt in &bucket_counts {
            acc += cnt;
            offsets.push(acc);
        }
        let mut off_w = BufWriter::new(File::create(out_dir.join("ivf_offsets.bin"))?);
        for &off in &offsets {
            off_w.write_all(&off.to_le_bytes())?;
        }
        off_w.flush()?;

        let mut codes_writer = BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(out_dir.join("ivf_codes.bin"))?,
        );
        let mut spans_writer = BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(out_dir.join("exact_spans.bin"))?,
        );

        type ScatterMsg = (Vec<Vec<u8>>, Vec<Vec<u8>>);
        let (ptx, prx) = mpsc::sync_channel::<ScatterMsg>(1);
        let pass4_res: Result<(), IngestError> = std::thread::scope(|s| {
            let scatter_handle = s.spawn(move || -> Result<(), io::Error> {
                let mut part_buf = vec![0u8; chunk_records * RADIX_RECORD_BYTES];
                for (p, part_path) in part_paths.iter().enumerate() {
                    let b_start = p * buckets_per_part;
                    let b_end = (b_start + buckets_per_part).min(k_eff);
                    let local_k = b_end.saturating_sub(b_start);
                    if local_k == 0 {
                        let _ = fs::remove_file(part_path);
                        continue;
                    }

                    let mut local_codes: Vec<Vec<u8>> = (0..local_k)
                        .map(|lb| Vec::with_capacity((bucket_counts[b_start + lb] as usize) * PQ_M))
                        .collect();
                    let mut local_spans: Vec<Vec<u8>> = (0..local_k)
                        .map(|lb| {
                            Vec::with_capacity(
                                (bucket_counts[b_start + lb] as usize) * SPAN_RECORD_BYTES,
                            )
                        })
                        .collect();

                    let part_len = fs::metadata(part_path)?.len() as usize;
                    let mut pr = BufReader::with_capacity(1024 * 1024, File::open(part_path)?);
                    let mut read_bytes = 0usize;
                    while read_bytes < part_len {
                        let to_read = (part_len - read_bytes).min(part_buf.len());
                        pr.read_exact(&mut part_buf[..to_read])?;
                        for rec in part_buf[..to_read].as_chunks::<RADIX_RECORD_BYTES>().0 {
                            let local_cid = usize::from(u16::from_le_bytes([rec[0], rec[1]]));
                            local_codes[local_cid].extend_from_slice(&rec[2..2 + PQ_M]);
                            local_spans[local_cid]
                                .extend_from_slice(&rec[2 + PQ_M..RADIX_RECORD_BYTES]);
                        }
                        read_bytes += to_read;
                    }
                    drop(pr);
                    let _ = fs::remove_file(part_path);

                    if ptx.send((local_codes, local_spans)).is_err() {
                        return Ok(());
                    }
                }
                Ok(())
            });

            for (local_codes, local_spans) in prx {
                for lb in 0..local_codes.len() {
                    if !local_codes[lb].is_empty() {
                        codes_writer.write_all(&local_codes[lb])?;
                        spans_writer.write_all(&local_spans[lb])?;
                    }
                }
            }

            scatter_handle
                .join()
                .map_err(|_| io::Error::other("pass4 scatter thread panicked"))??;
            Ok(())
        });
        pass4_res?;

        codes_writer.flush()?;
        spans_writer.flush()?;
        codes_writer
            .into_inner()
            .map_err(io::Error::from)?
            .sync_all()?;
        spans_writer
            .into_inner()
            .map_err(io::Error::from)?
            .sync_all()?;
        eprintln!(
            "[scatter] assembled {span_count} spans across {num_parts} radix partitions in {:.2}s",
            t_start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

pub struct TmidxBuilder {
    config: BuildConfig,
}

impl TmidxBuilder {
    pub const fn new(config: BuildConfig) -> Self {
        Self { config }
    }

    pub fn build(&self, dump_path: &Path, out_dir: &Path) -> Result<IndexManifest, IngestError> {
        let t_start = Instant::now();
        fs::create_dir_all(out_dir)?;

        let spans_tmp_path = out_dir.join("spans.tmp");
        let (files, raw_frame_count, span_count, sample) =
            self.pass1_ingest_dump(dump_path, &spans_tmp_path, t_start)?;

        if span_count == 0 {
            let _ = fs::remove_file(&spans_tmp_path);
            return Err(IngestError::EmptyCorpus);
        }

        let k_eff = (*self.config.ivf_k())
            .min(((span_count as usize) / 32).max(1))
            .max(1);
        let t_train = Instant::now();
        let model = HierarchicalIvfTrainer.train(&sample, k_eff, 12);

        let probe_count = *self.config.assign_probes();
        let assigner: Box<dyn CentroidAssigner> = if probe_count == 0 {
            Box::new(ExactAnnularAssigner { model: &model })
        } else {
            Box::new(HierarchicalProbeAssigner {
                model: &model,
                probe_super: probe_count,
            })
        };

        let residuals: Vec<[f32; CLD_DIM]> = sample
            .par_iter()
            .map(|v| {
                let cid = assigner.nearest(v);
                compute_residual(v, &model.centroids[cid])
            })
            .collect();
        let quantizer = ResidualPqQuantizer::train(&residuals, 12);
        eprintln!(
            "[train] ivf_k={k_eff} ({} super) + RPQ8 trained on {} samples in {:.2}s",
            model.super_centroids.len(),
            sample.len(),
            t_train.elapsed().as_secs_f64()
        );

        RadixBucketScatterer.partition_and_write(
            out_dir,
            &spans_tmp_path,
            &files,
            &model.centroids,
            &quantizer,
            assigner.as_ref(),
            span_count,
            t_start,
        )?;

        let manifest = IndexManifest::new(
            raw_frame_count,
            span_count,
            files.len() as u32,
            k_eff as u32,
            *self.config.dedup_l2(),
            *self.config.min_ac_energy(),
        );
        let manifest_file = File::create(out_dir.join("manifest.json"))?;
        serde_json::to_writer_pretty(manifest_file, &manifest)?;

        Ok(manifest)
    }

    fn pass1_ingest_dump(
        &self,
        dump_path: &Path,
        spans_tmp_path: &Path,
        t_start: Instant,
    ) -> Result<Pass1Output, IngestError> {
        let mut probe_file = File::open(dump_path)?;
        let mut magic = [0u8; 4];
        let n = probe_file.read(&mut magic)?;
        drop(probe_file);

        let file = File::open(dump_path)?;
        let reader: Box<dyn Read + Send> = if n == 4 && magic == ZSTD_MAGIC {
            Box::new(zstd::stream::read::Decoder::new(file)?)
        } else {
            Box::new(file)
        };
        let mut buf_reader = BufReader::with_capacity(4 * 1024 * 1024, reader);
        let col_map = find_copy_files_header(&mut buf_reader)?;

        let dedup = EpsilonSpanDeduplicator::new(
            *self.config.dedup_l2(),
            *self.config.dedup_window_sec(),
            *self.config.min_ac_energy(),
        );
        let parser = ColorLayoutJsonParser;
        let hex_decoder = PgHexByteaDecoder;

        let mut spans_writer =
            BufWriter::with_capacity(4 * 1024 * 1024, File::create(spans_tmp_path)?);
        let mut files: Vec<FileEntry> = Vec::new();
        let mut raw_frame_count = 0u64;
        let mut span_count = 0u64;
        let mut sampler =
            ReservoirSampler::new(*self.config.sample_size(), 0x517C_C1B7_2722_0A95u64);
        let max_files = *self.config.max_files();

        let (full_tx, full_rx) = mpsc::sync_channel::<RowBatch>(4);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<RowBatch>(4);
        for _ in 0..4 {
            let _ = recycle_tx.send(RowBatch::with_capacity());
        }

        thread_local! {
            static WORKER_SCRATCH: std::cell::RefCell<RowWorkerScratch> =
                std::cell::RefCell::new(RowWorkerScratch::new());
        }

        let consumer_res: Result<(), IngestError> = std::thread::scope(|s| {
            let producer = s.spawn(move || -> Result<(), io::Error> {
                let mut batch = recycle_rx
                    .recv()
                    .unwrap_or_else(|_| RowBatch::with_capacity());
                let mut sent_rows = 0usize;

                loop {
                    let start = batch.buf.len();
                    let bytes = buf_reader.read_until(b'\n', &mut batch.buf)?;
                    if bytes == 0 {
                        break;
                    }
                    while batch.buf.len() > start
                        && matches!(batch.buf.last(), Some(&b'\n' | &b'\r'))
                    {
                        batch.buf.pop();
                    }
                    if &batch.buf[start..] == b"\\." {
                        batch.buf.truncate(start);
                        break;
                    }
                    batch.ranges.push((start, batch.buf.len()));
                    sent_rows += 1;

                    let reached_limit = max_files.is_some_and(|m| sent_rows >= m);
                    if batch.len() >= 64 || reached_limit {
                        if full_tx.send(batch).is_err() {
                            return Ok(());
                        }
                        if reached_limit {
                            return Ok(());
                        }
                        batch = match recycle_rx.recv() {
                            Ok(mut b) => {
                                b.clear();
                                b
                            }
                            Err(_) => return Ok(()),
                        };
                    }
                }

                if !batch.is_empty() {
                    let _ = full_tx.send(batch);
                }
                Ok(())
            });

            let mut next_log = 1024usize;
            for mut batch in full_rx {
                let parsed: Vec<Option<(FileEntry, u64, Vec<u8>)>> = batch
                    .ranges
                    .par_iter()
                    .map(|&(start, end)| {
                        WORKER_SCRATCH.with(|cell| {
                            let mut scratch = cell.borrow_mut();
                            parse_file_row_bytes(
                                &batch.buf[start..end],
                                &col_map,
                                &hex_decoder,
                                &parser,
                                &dedup,
                                &mut scratch,
                            )
                        })
                    })
                    .collect();

                for (entry, raw_cnt, mut encoded_spans) in parsed.into_iter().flatten() {
                    let file_idx = FileIndex::new(files.len() as u32);
                    files.push(entry);
                    raw_frame_count += raw_cnt;

                    let f_clamped = file_idx.get().min(0x00FF_FFFF);
                    let f0 = (f_clamped & 0xFF) as u8;
                    let f1 = ((f_clamped >> 8) & 0xFF) as u8;
                    let f2 = ((f_clamped >> 16) & 0xFF) as u8;
                    for rec in encoded_spans.as_chunks_mut::<SPAN_RECORD_BYTES>().0 {
                        rec[21] = f0;
                        rec[22] = f1;
                        rec[23] = f2;
                    }

                    spans_writer.write_all(&encoded_spans)?;
                    sampler.process_encoded_spans(&encoded_spans);
                    span_count += (encoded_spans.len() / SPAN_RECORD_BYTES) as u64;
                }

                if files.len() >= next_log {
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let rate = (files.len() as f64) / elapsed.max(1e-6);
                    eprintln!(
                        "[ingest] {} files ({:.1} files/s) | {} raw -> {} spans | {:.1}s",
                        files.len(),
                        rate,
                        raw_frame_count,
                        span_count,
                        elapsed
                    );
                    next_log += 1024;
                }

                batch.clear();
                let _ = recycle_tx.send(batch);
            }

            if let Ok(Err(e)) = producer.join() {
                return Err(IngestError::Io(e));
            }
            Ok(())
        });

        consumer_res?;
        spans_writer.flush()?;
        Ok((files, raw_frame_count, span_count, sampler.into_vec()))
    }
}

fn find_copy_files_header(reader: &mut dyn BufRead) -> Result<ColumnMap, IngestError> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(IngestError::CopyHeaderNotFound);
        }
        let trimmed = line.trim();
        if (trimmed.starts_with("COPY public.files (") || trimmed.starts_with("COPY files ("))
            && trimmed.ends_with("FROM stdin;")
        {
            let start = trimmed.find('(').ok_or(IngestError::CopyHeaderNotFound)?;
            let end = trimmed.rfind(')').ok_or(IngestError::CopyHeaderNotFound)?;
            let cols: Vec<&str> = trimmed[start + 1..end].split(',').map(str::trim).collect();
            let find_req = |name: &'static str| -> Result<usize, IngestError> {
                cols.iter()
                    .position(|&c| c == name)
                    .ok_or(IngestError::MissingColumn(name))
            };
            let find_opt = |name: &str| -> Option<usize> { cols.iter().position(|&c| c == name) };

            return Ok(ColumnMap {
                id: find_req("id")?,
                anilist_id: find_req("anilist_id")?,
                episode_start: find_opt("episode_start"),
                episode_end: find_opt("episode_end"),
                path: find_req("path")?,
                duration: find_opt("duration"),
                color_layout: find_req("color_layout")?,
            });
        }
    }
}

fn parse_file_row_bytes(
    row: &[u8],
    col_map: &ColumnMap,
    hex_decoder: &PgHexByteaDecoder,
    parser: &ColorLayoutJsonParser,
    dedup: &EpsilonSpanDeduplicator,
    scratch: &mut RowWorkerScratch,
) -> Option<(FileEntry, u64, Vec<u8>)> {
    let fields: Vec<&[u8]> = row.split(|&b| b == b'\t').collect();
    let cl_field = *fields.get(col_map.color_layout)?;
    if cl_field == b"\\N" || cl_field.is_empty() {
        return None;
    }

    let id: u32 = std::str::from_utf8(fields.get(col_map.id)?)
        .ok()?
        .parse()
        .ok()?;
    let anilist_id: u32 = fields
        .get(col_map.anilist_id)
        .and_then(|s| {
            if *s == b"\\N" {
                None
            } else {
                std::str::from_utf8(s).ok()?.parse().ok()
            }
        })
        .unwrap_or(0);
    let episode_start = col_map
        .episode_start
        .and_then(|i| fields.get(i))
        .and_then(|s| {
            if *s == b"\\N" {
                None
            } else {
                std::str::from_utf8(s).ok()?.parse::<i16>().ok()
            }
        });
    let episode_end = col_map
        .episode_end
        .and_then(|i| fields.get(i))
        .and_then(|s| {
            if *s == b"\\N" {
                None
            } else {
                std::str::from_utf8(s).ok()?.parse::<i16>().ok()
            }
        });
    let duration = col_map
        .duration
        .and_then(|i| fields.get(i))
        .and_then(|s| {
            if *s == b"\\N" {
                None
            } else {
                std::str::from_utf8(s).ok()?.parse::<f32>().ok()
            }
        })
        .unwrap_or(0.0);

    let path_str = std::str::from_utf8(fields.get(col_map.path)?).ok()?;
    let raw_path = unescape_copy_text(path_str);
    let filename = raw_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&raw_path)
        .to_owned();

    if !hex_decoder.decode_into(cl_field, &mut scratch.hex_buf) {
        return None;
    }
    let json_bytes = scratch.zstd.decompress(&scratch.hex_buf)?;
    let raw_cnt = parser.parse_and_dedup_into(
        json_bytes,
        dedup,
        &mut scratch.frames_buf,
        &mut scratch.spans_buf,
    )?;
    if scratch.spans_buf.is_empty() {
        return None;
    }

    let mut encoded = Vec::with_capacity(scratch.spans_buf.len() * SPAN_RECORD_BYTES);
    let placeholder = FileIndex::new(0);
    for sp in &scratch.spans_buf {
        let rec = SpanRecord::encode(sp.vector(), placeholder, sp.from_sec(), sp.to_sec());
        encoded.extend_from_slice(&rec);
    }

    let entry = FileEntry::new(
        FileId::new(id),
        AnilistId::new(anilist_id),
        episode_start,
        episode_end,
        duration,
        filename,
    );
    Some((entry, raw_cnt, encoded))
}

fn unescape_copy_text(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn train_flat_kmeans(
    sample: &[[u8; CLD_DIM]],
    k: usize,
    iters: usize,
    seed: u64,
) -> Vec<[u8; CLD_DIM]> {
    let k = k.max(1);
    if sample.is_empty() {
        return vec![[16u8; CLD_DIM]; k];
    }
    let perm_sample: Vec<[i16; CLD_DIM]> = sample.iter().map(permute_cld_i16).collect();
    let mut centroids = Vec::with_capacity(k);
    let mut rng = seed;
    for _ in 0..k {
        let idx = (xorshift64(&mut rng) as usize) % sample.len();
        centroids.push(sample[idx]);
    }
    let mut perm_centroids: Vec<[i16; CLD_DIM]> = centroids.iter().map(permute_cld_i16).collect();

    for _ in 0..iters {
        let (sums, counts) = sample
            .par_iter()
            .zip(perm_sample.par_iter())
            .fold(
                || (vec![[0u64; CLD_DIM]; k], vec![0u64; k]),
                |(mut s, mut c), (v, pv)| {
                    let mut best_id = 0usize;
                    let mut best_dist = u32::MAX;
                    for (cid, pc) in perm_centroids.iter().enumerate() {
                        let d = l2_squared_cld_pds(pv, pc, best_dist);
                        if d < best_dist {
                            best_dist = d;
                            best_id = cid;
                        }
                    }
                    c[best_id] += 1;
                    for d in 0..CLD_DIM {
                        s[best_id][d] += u64::from(v[d]);
                    }
                    (s, c)
                },
            )
            .reduce(
                || (vec![[0u64; CLD_DIM]; k], vec![0u64; k]),
                |(mut s1, mut c1), (s2, c2)| {
                    for cid in 0..k {
                        c1[cid] += c2[cid];
                        for d in 0..CLD_DIM {
                            s1[cid][d] += s2[cid][d];
                        }
                    }
                    (s1, c1)
                },
            );

        for cid in 0..k {
            if let Some(cnt) = (counts[cid] > 0).then_some(counts[cid]) {
                for d in 0..CLD_DIM {
                    centroids[cid][d] = (sums[cid][d].checked_div(cnt).unwrap_or(0)) as u8;
                }
            } else {
                let idx = (xorshift64(&mut rng) as usize) % sample.len();
                centroids[cid] = sample[idx];
            }
            perm_centroids[cid] = permute_cld_i16(&centroids[cid]);
        }
    }

    centroids
}

#[inline]
pub fn nearest_centroid(v: &[u8; CLD_DIM], centroids: &[[u8; CLD_DIM]]) -> usize {
    let mut best_id = 0usize;
    let mut best_dist = u32::MAX;
    for (cid, c) in centroids.iter().enumerate() {
        let d = l2_squared_u32(v, c).get();
        if d < best_dist {
            best_dist = d;
            best_id = cid;
        }
    }
    best_id
}

#[inline]
pub fn compute_residual(v: &[u8; CLD_DIM], centroid: &[u8; CLD_DIM]) -> [f32; CLD_DIM] {
    let mut out = [0.0f32; CLD_DIM];
    for i in 0..CLD_DIM {
        out[i] = f32::from(v[i]) - f32::from(centroid[i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_color_layout_json_parser_parity() {
        let payload = br#"[
            {"vector": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33], "time": 12.5, "extra": {"a": [1, "x\"y"]}},
            {"time": 1.25e1, "vector": [16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16]},
            {"time": 99.0, "vector": [1,2,3]}
        ]"#;
        let mut frames = Vec::new();
        assert!(ColorLayoutJsonParser.parse_frames(payload, &mut frames));
        assert_eq!(frames.len(), 2);
        assert!((frames[0].time() - 12.5).abs() < 1e-5);
        assert_eq!(frames[0].vector().as_array()[0], 1);
        assert_eq!(frames[0].vector().as_array()[32], 33);
        assert!((frames[1].time() - 12.5).abs() < 1e-5);

        let mut empty = Vec::new();
        assert!(ColorLayoutJsonParser.parse_frames(b"  [ ] ", &mut empty));
        assert!(empty.is_empty());
    }

    #[test]
    fn test_exact_annular_assigner_matches_brute_force() {
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut sample = Vec::with_capacity(4000);
        for _ in 0..4000 {
            let mut v = [16u8; CLD_DIM];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = if i == 0 || i == 21 || i == 27 {
                    (xorshift64(&mut rng) % 64) as u8
                } else {
                    (xorshift64(&mut rng) % 32) as u8
                };
            }
            sample.push(v);
        }

        let model = HierarchicalIvfTrainer.train(&sample, 256, 6);
        let assigner = ExactAnnularAssigner { model: &model };
        for q in sample.iter().take(500) {
            let got = assigner.nearest(q);
            let expected = nearest_centroid(q, &model.centroids);
            let d_got = l2_squared_u32(q, &model.centroids[got]).get();
            let d_exp = l2_squared_u32(q, &model.centroids[expected]).get();
            assert_eq!(d_got, d_exp);
        }
    }

    #[test]
    fn test_fused_parse_and_dedup_matches_two_step() {
        let dedup = EpsilonSpanDeduplicator::new(4, 2.0, 15);
        let sorted_json = br#"[
            {"time":1.0,"vector":[30,22,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,32,16,16,16,16,16,32,16,16,16,16,16]},
            {"time":1.5,"vector":[30,22,17,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,32,16,16,16,16,16,32,16,16,16,16,16]},
            {"time":4.0,"vector":[40,25,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,32,16,16,16,16,16,32,16,16,16,16,16]}
        ]"#;
        let unsorted_json = br#"[
            {"time":4.0,"vector":[40,25,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,32,16,16,16,16,16,32,16,16,16,16,16]},
            {"time":1.0,"vector":[30,22,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,32,16,16,16,16,16,32,16,16,16,16,16]}
        ]"#;

        for payload in [sorted_json.as_slice(), unsorted_json.as_slice()] {
            let mut frames = Vec::new();
            assert!(ColorLayoutJsonParser.parse_frames(payload, &mut frames));
            frames.sort_unstable_by(|a, b| a.time().total_cmp(&b.time()));
            let expected = dedup.deduplicate(&frames);

            let mut fb = Vec::new();
            let mut got = Vec::new();
            let cnt =
                ColorLayoutJsonParser.parse_and_dedup_into(payload, &dedup, &mut fb, &mut got);
            assert_eq!(cnt, Some(frames.len() as u64));
            assert_eq!(got, expected);
        }
    }
}

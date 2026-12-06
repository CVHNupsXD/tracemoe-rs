use crate::cld::{l2_squared_u32, CLD_DIM, LOW_AC_ENERGY_WARN};
use crate::define_config_builder;
use crate::domain::{AnilistId, ColorLayoutVector, Similarity, SquaredL2};
use crate::ingest::compute_residual;
use crate::storage::PositionalFile;
use crate::tmidx::{
    FileEntry, IndexManifest, ResidualPqQuantizer, SpanRecord, PQ_M, SPAN_RECORD_BYTES,
};
use crate::traits::{SceneSearchEngine, VectorQuantizer};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

define_config_builder! {
    /// Query options for `TmidxSearchEngine`.
    pub struct SearchOptions -> SearchOptionsBuilder {
        nprobe: usize = 48,
        rerank_k: usize = 1024,
        limit: usize = 10,
        anilist_id: Option<AnilistId> = None,
        check_flip: bool = false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageMode {
    #[default]
    Disk,
    Ram,
}

impl StorageMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disk => "disk",
            Self::Ram => "ram",
        }
    }
}

impl std::str::FromStr for StorageMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "disk" => Ok(Self::Disk),
            "ram" => Ok(Self::Ram),
            other => Err(format!(
                "invalid storage mode '{other}': expected 'disk' or 'ram'"
            )),
        }
    }
}

enum CodesStorage {
    Disk(PositionalFile),
    Ram(Box<[u8]>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalSearchHit {
    pub anilist: u32,
    pub filename: String,
    pub episode: String,
    pub from: f32,
    pub at: f32,
    pub to: f32,
    pub duration: f32,
    pub similarity: f32,
    pub video: String,
    pub image: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalSearchResponse {
    pub frame_count: u64,
    pub error: String,
    pub search_ms: f64,
    pub low_confidence_warning: bool,
    pub result: Vec<LocalSearchHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStats {
    pub raw_frame_count: u64,
    pub span_count: u64,
    pub file_count: u32,
    pub ivf_k: u32,
    pub storage_mode: String,
    pub ram_bytes: u64,
    pub disk_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct HeapCandidate {
    dist_bits: u32,
    global_idx: usize,
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist_bits == other.dist_bits
    }
}
impl Eq for HeapCandidate {}
impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist_bits.cmp(&other.dist_bits)
    }
}

pub struct TmidxSearchEngine {
    manifest: IndexManifest,
    files: Vec<FileEntry>,
    anilist_to_files: HashMap<u32, HashSet<u32>>,
    centroids: Vec<[u8; CLD_DIM]>,
    quantizer: ResidualPqQuantizer,
    ivf_offsets: Vec<u64>,
    codes: CodesStorage,
    exact_spans: PositionalFile,
    storage_mode: StorageMode,
    ram_bytes: u64,
    disk_bytes: u64,
}

impl TmidxSearchEngine {
    pub fn open(index_dir: &Path) -> Result<Self, EngineError> {
        Self::open_with_mode(index_dir, StorageMode::Disk)
    }

    pub fn open_with_mode(index_dir: &Path, mode: StorageMode) -> Result<Self, EngineError> {
        let manifest: IndexManifest =
            serde_json::from_reader(BufReader::new(File::open(index_dir.join("manifest.json"))?))?;

        let files_meta = std::fs::metadata(index_dir.join("files.bin"))?.len();
        let files = FileEntry::read_all(&mut BufReader::new(File::open(
            index_dir.join("files.bin"),
        )?))?;
        let mut anilist_to_files: HashMap<u32, HashSet<u32>> = HashMap::new();
        for (idx, f) in files.iter().enumerate() {
            anilist_to_files
                .entry(f.anilist_id().get())
                .or_default()
                .insert(idx as u32);
        }

        let k = manifest.ivf_k() as usize;
        let mut cent_buf = vec![0u8; k * CLD_DIM];
        BufReader::new(File::open(index_dir.join("centroids.bin"))?).read_exact(&mut cent_buf)?;
        let centroids: Vec<[u8; CLD_DIM]> = cent_buf.as_chunks::<CLD_DIM>().0.to_vec();

        let quantizer = ResidualPqQuantizer::read_from(&mut BufReader::new(File::open(
            index_dir.join("pq_codebooks.bin"),
        )?))?;

        let mut off_buf = vec![0u8; (k + 1) * 8];
        BufReader::new(File::open(index_dir.join("ivf_offsets.bin"))?).read_exact(&mut off_buf)?;
        let ivf_offsets: Vec<u64> = off_buf
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();

        let codes_path = index_dir.join("ivf_codes.bin");
        let codes_file_len = std::fs::metadata(&codes_path)?.len();
        let spans_path = index_dir.join("exact_spans.bin");
        let spans_file_len = std::fs::metadata(&spans_path)?.len();

        let mut ram_bytes =
            files_meta + (cent_buf.len() as u64) + (33 * 256 * 4) + (off_buf.len() as u64);

        let codes = match mode {
            StorageMode::Disk => CodesStorage::Disk(PositionalFile::open_read(&codes_path)?),
            StorageMode::Ram => {
                let mut codes_vec = Vec::with_capacity((manifest.span_count() as usize) * PQ_M);
                File::open(&codes_path)?.read_to_end(&mut codes_vec)?;
                ram_bytes += codes_vec.len() as u64;
                CodesStorage::Ram(codes_vec.into_boxed_slice())
            }
        };

        let exact_spans = PositionalFile::open_read(&spans_path)?;

        Ok(Self {
            manifest,
            files,
            anilist_to_files,
            centroids,
            quantizer,
            ivf_offsets,
            codes,
            exact_spans,
            storage_mode: mode,
            ram_bytes,
            disk_bytes: codes_file_len + spans_file_len,
        })
    }

    fn probe_and_rerank(
        &self,
        q: &ColorLayoutVector,
        opts: &SearchOptions,
        allowed_files: Option<&HashSet<u32>>,
    ) -> Result<Vec<(u32, f32, f32, u32)>, EngineError> {
        let q_arr = q.as_array();
        let mut cent_dists: Vec<(u32, usize)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(cid, c)| (l2_squared_u32(q_arr, c).get(), cid))
            .collect();
        cent_dists.sort_unstable_by_key(|&(d, _)| d);

        let nprobe = (*opts.nprobe()).min(self.centroids.len()).max(1);
        let rerank_k = (*opts.rerank_k()).max(1);

        let bucket_heaps: Result<Vec<BinaryHeap<HeapCandidate>>, EngineError> = cent_dists
            [..nprobe]
            .par_iter()
            .map(|&(_, cid)| {
                let start = self.ivf_offsets[cid] as usize;
                let end = self.ivf_offsets[cid + 1] as usize;
                let mut local_heap: BinaryHeap<HeapCandidate> =
                    BinaryHeap::with_capacity(rerank_k.min(end.saturating_sub(start)) + 1);
                if start >= end {
                    return Ok(local_heap);
                }

                let residual = compute_residual(q_arr, &self.centroids[cid]);
                let lut = self.quantizer.build_adc_lut(&residual);

                let count = end - start;
                let mut disk_buf;
                let slice: &[u8] = match &self.codes {
                    CodesStorage::Disk(file) => {
                        disk_buf = vec![0u8; count * PQ_M];
                        file.read_exact_at((start * PQ_M) as u64, &mut disk_buf)?;
                        &disk_buf
                    }
                    CodesStorage::Ram(buf) => &buf[start * PQ_M..end * PQ_M],
                };

                for (local_i, code) in slice.as_chunks::<PQ_M>().0.iter().enumerate() {
                    let approx = ResidualPqQuantizer::score_code(&lut, code);
                    let dist_bits = approx.to_bits();
                    let global_idx = start + local_i;

                    if local_heap.len() < rerank_k {
                        local_heap.push(HeapCandidate {
                            dist_bits,
                            global_idx,
                        });
                    } else if let Some(top) = local_heap.peek() {
                        if dist_bits < top.dist_bits {
                            local_heap.pop();
                            local_heap.push(HeapCandidate {
                                dist_bits,
                                global_idx,
                            });
                        }
                    }
                }
                Ok(local_heap)
            })
            .collect();

        let mut global_heap: BinaryHeap<HeapCandidate> = BinaryHeap::with_capacity(rerank_k + 1);
        for local_heap in bucket_heaps? {
            for cand in local_heap {
                if global_heap.len() < rerank_k {
                    global_heap.push(cand);
                } else if let Some(top) = global_heap.peek() {
                    if cand.dist_bits < top.dist_bits {
                        global_heap.pop();
                        global_heap.push(cand);
                    }
                }
            }
        }

        // Elevator-sort by global_idx for monotonic forward NVMe reads
        let mut sorted_cands: Vec<HeapCandidate> = global_heap.into_vec();
        sorted_cands.sort_unstable_by_key(|c| c.global_idx);

        let mut raw_hits: Vec<(u32, f32, f32, u32)> = Vec::with_capacity(sorted_cands.len());
        let mut span_buf = [0u8; SPAN_RECORD_BYTES];

        for cand in sorted_cands {
            let offset = (cand.global_idx as u64) * (SPAN_RECORD_BYTES as u64);
            self.exact_spans.read_exact_at(offset, &mut span_buf)?;
            let dec = SpanRecord::decode(&span_buf);
            let fidx = dec.file_idx().get();
            if let Some(allowed) = allowed_files {
                if !allowed.contains(&fidx) {
                    continue;
                }
            }
            let exact_l2 = l2_squared_u32(q_arr, dec.vector().as_array()).get();
            raw_hits.push((fidx, dec.from_sec(), dec.to_sec(), exact_l2));
        }

        Ok(raw_hits)
    }
}

impl SceneSearchEngine for TmidxSearchEngine {
    fn search_vectors(
        &self,
        queries: &[ColorLayoutVector],
        opts: &SearchOptions,
    ) -> Result<LocalSearchResponse, EngineError> {
        let t0 = Instant::now();
        let allowed_files = opts
            .anilist_id()
            .map(|aid| self.anilist_to_files.get(&aid.get()));

        if let Some(None) = allowed_files {
            return Ok(LocalSearchResponse {
                frame_count: self.manifest.raw_frame_count(),
                error: String::new(),
                search_ms: t0.elapsed().as_secs_f64() * 1000.0,
                low_confidence_warning: false,
                result: Vec::new(),
            });
        }
        let allowed_set = allowed_files.flatten();

        let mut low_confidence = false;
        let mut all_raw: Vec<(u32, f32, f32, u32)> = Vec::new();
        for q in queries {
            if q.ac_energy().get() < LOW_AC_ENERGY_WARN {
                low_confidence = true;
            }
            all_raw.extend(self.probe_and_rerank(q, opts, allowed_set)?);
            if *opts.check_flip() {
                let flipped = q.flip_horizontal();
                all_raw.extend(self.probe_and_rerank(&flipped, opts, allowed_set)?);
            }
        }

        all_raw.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let mut merged: Vec<(u32, f32, f32, f32, u32)> = Vec::new();

        for (fidx, from_s, to_s, l2) in all_raw {
            if let Some(last) = merged.last_mut() {
                if last.0 == fidx && (from_s - last.3).abs() < 5.0 {
                    last.1 = last.1.min(from_s);
                    last.3 = last.3.max(to_s);
                    if l2 < last.4 {
                        last.4 = l2;
                        last.2 = from_s;
                    }
                    continue;
                }
            }
            merged.push((fidx, from_s, from_s, to_s, l2));
        }

        merged.sort_unstable_by_key(|m| m.4);

        let limit = *opts.limit();
        let mut results = Vec::with_capacity(limit.min(merged.len()));
        for (fidx, from_s, at_s, to_s, l2) in merged.into_iter().take(limit) {
            if let Some(file) = self.files.get(fidx as usize) {
                let sim = Similarity::from_l2_sq(SquaredL2::new(l2)).as_f32();
                results.push(LocalSearchHit {
                    anilist: file.anilist_id().get(),
                    filename: file.filename().to_owned(),
                    episode: file.episode_string(),
                    from: (from_s * 100.0).round() / 100.0,
                    at: (at_s * 100.0).round() / 100.0,
                    to: (to_s * 100.0).round() / 100.0,
                    duration: file.duration(),
                    similarity: sim,
                    video: String::new(),
                    image: String::new(),
                });
            }
        }

        Ok(LocalSearchResponse {
            frame_count: self.manifest.raw_frame_count(),
            error: String::new(),
            search_ms: t0.elapsed().as_secs_f64() * 1000.0,
            low_confidence_warning: low_confidence,
            result: results,
        })
    }

    fn stats(&self) -> EngineStats {
        EngineStats {
            raw_frame_count: self.manifest.raw_frame_count(),
            span_count: self.manifest.span_count(),
            file_count: self.manifest.file_count(),
            ivf_k: self.manifest.ivf_k(),
            storage_mode: self.storage_mode.as_str().to_owned(),
            ram_bytes: self.ram_bytes,
            disk_bytes: self.disk_bytes,
        }
    }
}

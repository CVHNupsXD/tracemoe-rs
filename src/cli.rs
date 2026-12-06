use crate::cld::{
    l2_squared_u32, Mpeg7CldExtractor, Mpeg7WeightedMetric, CLD_DIM, LOW_AC_ENERGY_WARN,
};
use crate::dedup::{EpsilonSpanDeduplicator, ExactWindowDeduplicator};
use crate::domain::{AnilistId, ColorLayoutVector, RawFrame, Similarity};
use crate::ingest::{BuildConfig, TmidxBuilder};
use crate::preprocess::{BorderAwarePreprocessor, CutBordersMode, PreprocessorConfig};
use crate::search_engine::{SearchOptions, StorageMode, TmidxSearchEngine};
use crate::server::HttpServer;
use crate::tmidx::xorshift64;
use crate::traits::{
    DistanceMetric, FeatureExtractor, FrameDeduplicator, ImagePreprocessor, SceneSearchEngine,
};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "tracemoe-rs",
    version,
    about = "Ultra-efficient, safe OOP Rust anime scene search engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Build a compact .tmidx index directly from a Hugging Face .sql.zst dump (no Postgres/Milvus)
    Build {
        #[arg(long)]
        dump: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Search a local .tmidx index 100% offline with an anime screenshot
    Search {
        image: PathBuf,
        #[arg(long)]
        index: PathBuf,
        #[arg(long, default_value_t = 2)]
        cut_borders: u8,
        #[arg(long, default_value = "disk")]
        storage_mode: StorageMode,
        #[arg(long)]
        flip: bool,
        #[arg(long)]
        anilist_id: Option<u32>,
        #[arg(long)]
        json: bool,
    },
    /// Extract MPEG-7 CLD vector & 21-byte hash from an image (optionally compare with live trace.moe)
    Inspect {
        image: PathBuf,
        #[arg(long, default_value_t = 2)]
        cut_borders: u8,
        #[arg(long)]
        compare_live: bool,
        #[arg(long)]
        json: bool,
    },
    /// Compare two anime screenshots using exact L2^2, similarity, and horizontal-flip invariance
    Compare {
        image_a: PathBuf,
        image_b: PathBuf,
        #[arg(long, default_value_t = 1)]
        cut_borders: u8,
    },
    /// Benchmark CPU throughput and recall/latency (optionally against an existing .tmidx index)
    Bench {
        /// Optional path to an existing .tmidx directory to evaluate Recall@1/10 & latency on real spans
        #[arg(long)]
        index: Option<PathBuf>,
        /// Number of noisy queries to evaluate when --index is set
        #[arg(long, default_value_t = 200)]
        queries: usize,
    },
    /// Start the HTTP API server (/health, /extract, /search)
    Serve {
        #[arg(long, env = "TRACEMOE_INDEX_DIR")]
        index: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1:8085")]
        bind: String,
        #[arg(long, env = "TRACEMOE_SECRET")]
        secret: Option<String>,
        #[arg(long, default_value = "disk", env = "TRACEMOE_STORAGE_MODE")]
        storage_mode: StorageMode,
        #[arg(long, env = "TRACEMOE_UPSTREAM_VECTOR_URL")]
        upstream_vector_url: Option<String>,
    },
}

pub struct Application;

impl Application {
    pub async fn run() -> anyhow::Result<()> {
        let cli = Cli::parse();
        let preprocessor = Arc::new(BorderAwarePreprocessor::new(PreprocessorConfig::default()));
        let extractor = Arc::new(Mpeg7CldExtractor::new());

        match cli.command {
            Commands::Build { dump, out } => {
                let cfg = BuildConfig::default();
                let builder = TmidxBuilder::new(cfg);
                let t0 = Instant::now();
                let manifest = builder.build(&dump, &out)?;
                println!(
                    "Built .tmidx at {} in {:.2}s: {} files | {} raw -> {} spans | ivf_k={}",
                    out.display(),
                    t0.elapsed().as_secs_f64(),
                    manifest.file_count(),
                    manifest.raw_frame_count(),
                    manifest.span_count(),
                    manifest.ivf_k()
                );
            }
            Commands::Search {
                image,
                index,
                cut_borders,
                storage_mode,
                flip,
                anilist_id,
                json,
            } => {
                let engine = TmidxSearchEngine::open_with_mode(&index, storage_mode)?;
                let bytes = std::fs::read(&image)?;
                let pair = preprocessor.prepare(&bytes, CutBordersMode::from_u8(cut_borders))?;
                let orig = extractor.extract(pair.original());
                let mut queries = vec![orig];
                if let Some(cut) = pair.cut() {
                    let cv = extractor.extract(cut);
                    if cv != orig {
                        queries.push(cv);
                    }
                }
                let opts = SearchOptions::builder()
                    .check_flip(flip)
                    .anilist_id(anilist_id.map(AnilistId::new))
                    .build();
                let resp = engine.search_vectors(&queries, &opts)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                } else {
                    println!(
                        "Searched {} frames in {:.2} ms{}",
                        resp.frame_count,
                        resp.search_ms,
                        if resp.low_confidence_warning {
                            " [WARNING: low AC energy / dark or flat image]"
                        } else {
                            ""
                        }
                    );
                    for (i, hit) in resp.result.iter().enumerate() {
                        println!(
                            "  #{}: {:5.1}% | AniList {} | Ep {} | {:.2}s-{:.2}s | {}",
                            i + 1,
                            hit.similarity * 100.0,
                            hit.anilist,
                            if hit.episode.is_empty() {
                                "-"
                            } else {
                                &hit.episode
                            },
                            hit.from,
                            hit.to,
                            hit.filename
                        );
                    }
                }
            }
            Commands::Inspect {
                image,
                cut_borders,
                compare_live,
                json,
            } => {
                let bytes = std::fs::read(&image)?;
                let t0 = Instant::now();
                let pair = preprocessor.prepare(&bytes, CutBordersMode::from_u8(cut_borders))?;
                let orig_vec = extractor.extract(pair.original());
                let orig_hash = orig_vec.encode_base64url();
                let flipped_hash = orig_vec.flip_horizontal().encode_base64url();
                let active_vec = pair.cut().map_or(orig_vec, |c| extractor.extract(c));
                let active_hash = active_vec.encode_base64url();
                let energy = active_vec.ac_energy().get();
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "extractMs": elapsed_ms,
                            "originalHash": orig_hash,
                            "activeHash": active_hash,
                            "flippedHash": flipped_hash,
                            "acEnergy": energy,
                            "lowConfidenceWarning": energy < LOW_AC_ENERGY_WARN,
                            "vector": orig_vec.as_slice(),
                            "cropRect": pair.cut().and_then(super::preprocess::PreparedFrame::crop_rect),
                        }))?
                    );
                } else {
                    println!("File         : {}", image.display());
                    println!("Extract time : {elapsed_ms:.2} ms");
                    println!(
                        "Original dims: {}x{}",
                        pair.original().width(),
                        pair.original().height()
                    );
                    if let Some(cut) = pair.cut() {
                        println!(
                            "Cropped dims : {}x{} ({:?})",
                            cut.width(),
                            cut.height(),
                            cut.crop_rect()
                        );
                    }
                    println!(
                        "AC Energy    : {}{}",
                        energy,
                        if energy < LOW_AC_ENERGY_WARN {
                            " [LOW DETAIL / DARK FRAME WARNING]"
                        } else {
                            ""
                        }
                    );
                    println!("21B Hash     : {active_hash}");
                    println!("Flipped Hash : {flipped_hash}");
                    println!("33-D Vector  : {:?}", orig_vec.as_array());
                }

                if compare_live {
                    println!("\nQuerying https://api.trace.moe/search?vector={active_hash} (21 bytes only)...");
                    let client = reqwest::Client::new();
                    let resp: serde_json::Value = client
                        .get(format!("https://api.trace.moe/search?vector={active_hash}"))
                        .send()
                        .await?
                        .json()
                        .await?;
                    if let Some(results) = resp.get("result").and_then(|r| r.as_array()) {
                        for (i, r) in results.iter().take(5).enumerate() {
                            let sim = r
                                .get("similarity")
                                .and_then(serde_json::Value::as_f64)
                                .unwrap_or(0.0)
                                * 100.0;
                            let aid = r
                                .get("anilist")
                                .and_then(serde_json::Value::as_u64)
                                .unwrap_or(0);
                            let ep = r
                                .get("episode")
                                .map_or_else(String::new, std::string::ToString::to_string);
                            let file = r.get("filename").and_then(|v| v.as_str()).unwrap_or("");
                            println!(
                                "  #{}: {:5.1}% | AniList {} | Ep {} | {}",
                                i + 1,
                                sim,
                                aid,
                                ep,
                                file
                            );
                        }
                    }
                }
            }
            Commands::Compare {
                image_a,
                image_b,
                cut_borders,
            } => {
                let mode = CutBordersMode::from_u8(cut_borders);
                let pa = preprocessor.prepare(&std::fs::read(&image_a)?, mode)?;
                let pb = preprocessor.prepare(&std::fs::read(&image_b)?, mode)?;
                let va = extractor.extract(pa.cut().unwrap_or_else(|| pa.original()));
                let vb = extractor.extract(pb.cut().unwrap_or_else(|| pb.original()));
                let vb_flip = vb.flip_horizontal();

                let l2 = l2_squared_u32(va.as_array(), vb.as_array());
                let l2_flip = l2_squared_u32(va.as_array(), vb_flip.as_array());
                let weighted = Mpeg7WeightedMetric.distance(&va, &vb);
                println!(
                    "L2^2 (direct)        : {} (similarity: {:.2}%)",
                    l2,
                    Similarity::from_l2_sq(l2).as_percent()
                );
                println!(
                    "L2^2 (horiz-flipped) : {} (similarity: {:.2}%)",
                    l2_flip,
                    Similarity::from_l2_sq(l2_flip).as_percent()
                );
                println!("MPEG-7 weighted dist : {weighted:.3}");
            }
            Commands::Bench { index, queries } => {
                if let Some(index_dir) = index {
                    run_index_verification(&index_dir, queries)?;
                    return Ok(());
                }
                const COUNT: usize = 500_000;
                let mut vectors = Vec::with_capacity(COUNT);
                for i in 0..COUNT {
                    let mut v = [16u8; CLD_DIM];
                    v[0] = ((i * 7) % 64) as u8;
                    v[1] = ((i * 13) % 32) as u8;
                    v[21] = ((i * 3) % 64) as u8;
                    vectors.push(ColorLayoutVector::new(v));
                }

                let t_pack = Instant::now();
                let mut packed_sum = 0u64;
                for v in &vectors {
                    let p = v.pack_21();
                    let u = p.unpack();
                    packed_sum += u64::from(u.as_array()[0]);
                }
                let pack_secs = t_pack.elapsed().as_secs_f64();

                let query = vectors[0];
                let t_scan = Instant::now();
                let mut min_l2 = u32::MAX;
                for v in &vectors {
                    let d =
                        std::hint::black_box(l2_squared_u32(query.as_array(), v.as_array()).get());
                    if d < min_l2 {
                        min_l2 = d;
                    }
                }
                let _ = std::hint::black_box(min_l2);
                let scan_secs = t_scan.elapsed().as_secs_f64();

                let frames: Vec<RawFrame> = (0..10_000)
                    .map(|i| {
                        let mut v = [16u8; CLD_DIM];
                        v[0] = ((i / 12) % 64) as u8;
                        v[1] = (16 + (i % 2)) as u8;
                        v[2] = 22;
                        RawFrame::new((i as f32) * 0.1, ColorLayoutVector::new(v))
                    })
                    .collect();
                let exact = ExactWindowDeduplicator.deduplicate(&frames);
                let eps = EpsilonSpanDeduplicator::new(2, 2.0, 15).deduplicate(&frames);

                println!("Benchmarked {COUNT} vectors (guard={packed_sum}):");
                println!(
                    "  21B pack+unpack : {:.2} M vec/s ({:.2} ms)",
                    (COUNT as f64) / pack_secs / 1e6,
                    pack_secs * 1000.0
                );
                println!(
                    "  Integer L2^2    : {:.2} M vec/s ({:.2} ms)",
                    (COUNT as f64) / scan_secs / 1e6,
                    scan_secs * 1000.0
                );
                println!(
                    "  Temporal dedup  : 10,000 raw -> {} exact-2s -> {} epsilon(L2^2<=2) spans ({:.1}x reduction)",
                    exact.len(),
                    eps.len(),
                    10_000.0 / (eps.len().max(1) as f64)
                );

                run_recall_benchmark()?;
            }
            Commands::Serve {
                index,
                bind,
                secret,
                storage_mode,
                upstream_vector_url,
            } => {
                let engine: Option<Arc<dyn SceneSearchEngine>> = match index {
                    Some(dir) => {
                        let loaded = TmidxSearchEngine::open_with_mode(&dir, storage_mode)?;
                        println!(
                            "Loaded .tmidx from {} ({} spans, {} files, mode={}, ram={:.2} MB)",
                            dir.display(),
                            loaded.stats().span_count,
                            loaded.stats().file_count,
                            loaded.stats().storage_mode,
                            (loaded.stats().ram_bytes as f64) / (1024.0 * 1024.0)
                        );
                        Some(Arc::new(loaded))
                    }
                    None => None,
                };
                let server = HttpServer::new(
                    preprocessor,
                    extractor,
                    engine,
                    secret,
                    upstream_vector_url,
                    48,
                );
                let listener = tokio::net::TcpListener::bind(&bind).await?;
                println!("tracemoe-rs listening on http://{bind}");
                axum::serve(listener, server.into_router()).await?;
            }
        }

        Ok(())
    }
}

fn run_recall_benchmark() -> anyhow::Result<()> {
    use std::fmt::Write as _;
    use std::io::Write as _;

    const N_FILES: usize = 200;
    const FRAMES_PER_FILE: usize = 500; // 100,000 vectors total
    const N_QUERIES: usize = 50;

    let tmp_dir = std::env::temp_dir().join(format!("tracemoe_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)?;
    let dump_path = tmp_dir.join("bench.sql");
    let index_dir = tmp_dir.join("bench.tmidx");

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut all_vecs: Vec<(u32, ColorLayoutVector)> = Vec::with_capacity(N_FILES * FRAMES_PER_FILE);
    let mut sql = String::from(
        "COPY public.files (id, anilist_id, episode_start, episode_end, path, duration, color_layout) FROM stdin;\n",
    );

    for f in 0..N_FILES {
        let aid = 10_000 + (f as u32);
        let mut frames_json = Vec::with_capacity(FRAMES_PER_FILE);
        for t in 0..FRAMES_PER_FILE {
            let mut v = [16u8; CLD_DIM];
            v[0] = (xorshift64(&mut rng) % 56 + 4) as u8;
            v[21] = (xorshift64(&mut rng) % 48 + 8) as u8;
            v[27] = (xorshift64(&mut rng) % 48 + 8) as u8;
            for slot in &mut v[1..21] {
                *slot = (xorshift64(&mut rng) % 15 + 9) as u8;
            }
            for slot in &mut v[22..27] {
                *slot = (xorshift64(&mut rng) % 11 + 11) as u8;
            }
            for slot in &mut v[28..33] {
                *slot = (xorshift64(&mut rng) % 11 + 11) as u8;
            }
            let cld = ColorLayoutVector::new(v);
            all_vecs.push((aid, cld));
            frames_json.push(serde_json::json!({
                "time": (t as f32) * 3.0,
                "vector": v.as_slice()
            }));
        }
        let zst_bytes = zstd::stream::encode_all(serde_json::to_vec(&frames_json)?.as_slice(), 1)?;
        let mut hex = String::with_capacity(2 + zst_bytes.len() * 2);
        hex.push_str("\\\\x");
        for &b in &zst_bytes {
            let _ = write!(hex, "{b:02x}");
        }
        let _ = writeln!(
            sql,
            "{}\t{}\t1\t1\t/anime/bench_{}.mkv\t1500.0\t{}",
            f + 1,
            aid,
            f + 1,
            hex
        );
    }
    sql.push_str("\\.\n");
    std::fs::File::create(&dump_path)?.write_all(sql.as_bytes())?;

    let cfg = BuildConfig::builder()
        .ivf_k(256)
        .dedup_l2(0)
        .min_ac_energy(0)
        .sample_size(50_000)
        .build();
    let t_build = Instant::now();
    let manifest = TmidxBuilder::new(cfg).build(&dump_path, &index_dir)?;
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let mut queries = Vec::with_capacity(N_QUERIES);
    let mut gt_top1 = Vec::with_capacity(N_QUERIES);
    for _qi in 0..N_QUERIES {
        let idx = (xorshift64(&mut rng) as usize) % all_vecs.len();
        let (true_aid, base_v) = all_vecs[idx];
        let mut qv = *base_v.as_array();
        // Realistic compression/crop noise: +/- 1 on 4 dimensions
        for d in [1usize, 2, 3, 22] {
            qv[d] = qv[d].saturating_add(1).min(31);
        }
        let q_cld = ColorLayoutVector::new(qv);
        queries.push(q_cld);
        gt_top1.push(true_aid);
    }

    println!(
        "\nEnd-to-End Accuracy & Latency Benchmark ({} vectors, ivf_k={}, built in {:.2} ms, {} noisy queries):",
        manifest.span_count(),
        manifest.ivf_k(),
        build_ms,
        N_QUERIES
    );

    for mode in [StorageMode::Disk, StorageMode::Ram] {
        let engine = TmidxSearchEngine::open_with_mode(&index_dir, mode)?;
        let opts = SearchOptions::builder().nprobe(32).rerank_k(1024).build();
        let mut hits_at_1 = 0usize;
        let mut hits_at_10 = 0usize;
        let mut latencies_ms = Vec::with_capacity(N_QUERIES);

        for (q, &expected_aid) in queries.iter().zip(gt_top1.iter()) {
            let resp = engine.search_vectors(&[*q], &opts)?;
            latencies_ms.push(resp.search_ms);
            if resp
                .result
                .first()
                .is_some_and(|h| h.anilist == expected_aid)
            {
                hits_at_1 += 1;
            }
            if resp.result.iter().any(|h| h.anilist == expected_aid) {
                hits_at_10 += 1;
            }
        }
        latencies_ms.sort_by(f64::total_cmp);
        let p50 = latencies_ms[latencies_ms.len() / 2];
        let p99 = latencies_ms[(latencies_ms.len() * 99) / 100];
        let stats = engine.stats();
        println!(
            "  mode={:<4} | Recall@1: {:5.1}% | Recall@10: {:5.1}% | p50: {:5.2} ms | p99: {:5.2} ms | Engine RAM: {:.2} MB | Disk: {:.2} MB",
            stats.storage_mode,
            (hits_at_1 as f64) * 100.0 / (N_QUERIES as f64),
            (hits_at_10 as f64) * 100.0 / (N_QUERIES as f64),
            p50,
            p99,
            (stats.ram_bytes as f64) / (1024.0 * 1024.0),
            (stats.disk_bytes as f64) / (1024.0 * 1024.0),
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
    Ok(())
}

fn run_index_verification(index_dir: &Path, n_queries: usize) -> anyhow::Result<()> {
    use crate::storage::PositionalFile;
    use crate::tmidx::{FileEntry, IndexManifest, SpanRecord, SPAN_RECORD_BYTES};
    use std::fs::File;
    use std::io::BufReader;

    let q_manifest: IndexManifest =
        serde_json::from_reader(BufReader::new(File::open(index_dir.join("manifest.json"))?))?;
    let q_files = FileEntry::read_all(&mut BufReader::new(File::open(
        index_dir.join("files.bin"),
    )?))?;
    let q_spans = PositionalFile::open_read(&index_dir.join("exact_spans.bin"))?;

    let total_spans = q_manifest.span_count().max(1);
    let mut rng = 0xABCD_1234_5678_9EF0u64;
    let mut queries = Vec::with_capacity(n_queries);
    let mut gt_aid = Vec::with_capacity(n_queries);
    let mut span_buf = [0u8; SPAN_RECORD_BYTES];
    let mut attempts = 0usize;

    while queries.len() < n_queries && attempts < n_queries * 10 {
        attempts += 1;
        let idx = xorshift64(&mut rng) % total_spans;
        q_spans.read_exact_at(idx * (SPAN_RECORD_BYTES as u64), &mut span_buf)?;
        let dec = SpanRecord::decode(&span_buf);
        let fidx = dec.file_idx().get() as usize;
        let Some(file) = q_files.get(fidx) else {
            continue;
        };
        let aid = file.anilist_id().get();
        if aid == 0 || dec.vector().ac_energy().get() < 25 {
            continue;
        }
        let mut qv = *dec.vector().as_array();
        for d in [1usize, 2, 3, 22] {
            qv[d] = qv[d].saturating_add(1).min(31);
        }
        queries.push(ColorLayoutVector::new(qv));
        gt_aid.push(aid);
    }

    println!(
        "Verifying {} ({} noisy real queries):",
        index_dir.display(),
        queries.len()
    );

    for mode in [StorageMode::Disk, StorageMode::Ram] {
        let engine = TmidxSearchEngine::open_with_mode(index_dir, mode)?;
        let opts = SearchOptions::default();
        let mut hits_1 = 0usize;
        let mut hits_10 = 0usize;
        let mut sim_sum = 0.0f64;
        let mut latencies = Vec::with_capacity(queries.len());

        for (q, &expected_aid) in queries.iter().zip(gt_aid.iter()) {
            let resp = engine.search_vectors(&[*q], &opts)?;
            latencies.push(resp.search_ms);
            if let Some(top) = resp.result.first() {
                sim_sum += f64::from(top.similarity);
                if top.anilist == expected_aid {
                    hits_1 += 1;
                }
            }
            if resp.result.iter().any(|h| h.anilist == expected_aid) {
                hits_10 += 1;
            }
        }

        latencies.sort_by(f64::total_cmp);
        let p50 = latencies[latencies.len() / 2];
        let p99 = latencies[(latencies.len() * 99) / 100];
        let stats = engine.stats();
        let n_f = queries.len().max(1) as f64;
        println!(
            "  mode={:<4} | Recall@1: {:5.1}% | Recall@10: {:5.1}% | MeanTop1Sim: {:.4} | p50: {:5.2} ms | p99: {:5.2} ms | RAM: {:.2} MB | Disk: {:.2} MB",
            stats.storage_mode,
            (hits_1 as f64) * 100.0 / n_f,
            (hits_10 as f64) * 100.0 / n_f,
            sim_sum / n_f,
            p50,
            p99,
            (stats.ram_bytes as f64) / (1024.0 * 1024.0),
            (stats.disk_bytes as f64) / (1024.0 * 1024.0),
        );
    }

    Ok(())
}

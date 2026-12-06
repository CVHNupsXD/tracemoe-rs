#![forbid(unsafe_code)]

use image::{DynamicImage, ImageBuffer, Rgb};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use tempfile::TempDir;
use tracemoe_rs::cld::Mpeg7CldExtractor;
use tracemoe_rs::domain::{AnilistId, ColorLayoutVector};
use tracemoe_rs::ingest::{BuildConfig, TmidxBuilder};
use tracemoe_rs::preprocess::{BorderAwarePreprocessor, CutBordersMode, PreprocessorConfig};
use tracemoe_rs::search_engine::{SearchOptions, StorageMode, TmidxSearchEngine};
use tracemoe_rs::traits::{FeatureExtractor, ImagePreprocessor, SceneSearchEngine};

fn make_gradient_frame(seed: u8) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    let w = 160u32;
    let h = 90u32;
    let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 2 + u32::from(seed) * 37) % 256) as u8;
            let g = ((y * 3 + u32::from(seed) * 53) % 256) as u8;
            let b = (((x + y) + u32::from(seed) * 71) % 256) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    let mut png_bytes = std::io::Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone()).write_to(&mut png_bytes, image::ImageFormat::Png)?;

    let flipped = image::imageops::flip_horizontal(&img);
    let mut flip_bytes = std::io::Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(flipped).write_to(&mut flip_bytes, image::ImageFormat::Png)?;
    Ok((png_bytes.into_inner(), flip_bytes.into_inner()))
}

fn pg_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(2 + bytes.len() * 2);
    s.push_str("\\\\x");
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn extract_query_vectors(
    prep: &dyn ImagePreprocessor,
    ext: &dyn FeatureExtractor,
    image_bytes: &[u8],
) -> anyhow::Result<(ColorLayoutVector, Vec<ColorLayoutVector>)> {
    let pair = prep.prepare(image_bytes, CutBordersMode::Dual)?;
    let orig = ext.extract(pair.original());
    let mut queries = vec![orig];
    if let Some(cut) = pair.cut() {
        let cut_vec = ext.extract(cut);
        if cut_vec != orig {
            queries.push(cut_vec);
        }
    }
    Ok((orig, queries))
}

fn run_self_contained_demo() -> anyhow::Result<()> {
    let tmp = TempDir::new()?;
    let dump_path = tmp.path().join("demo_dump.sql.zst");
    let index_dir = tmp.path().join("demo.tmidx");

    let prep = BorderAwarePreprocessor::new(PreprocessorConfig::default());
    let ext = Mpeg7CldExtractor::new();

    let (target_png, target_flip_png) = make_gradient_frame(1)?;
    let (other_png, _) = make_gradient_frame(4)?;

    let v_target = ext.extract(prep.prepare(&target_png, CutBordersMode::Off)?.original());
    let v_other = ext.extract(prep.prepare(&other_png, CutBordersMode::Off)?.original());

    let frames_file1 = serde_json::json!([
        {"time": 10.0, "vector": v_target.as_slice()}
    ]);
    let frames_file2 = serde_json::json!([
        {"time": 25.0, "vector": v_other.as_slice()}
    ]);

    let zst1 = zstd::stream::encode_all(serde_json::to_vec(&frames_file1)?.as_slice(), 3)?;
    let zst2 = zstd::stream::encode_all(serde_json::to_vec(&frames_file2)?.as_slice(), 3)?;

    let sql = format!(
        "COPY public.files (id, anilist_id, episode_start, episode_end, path, duration, color_layout) FROM stdin;\n\
         1\t20629\t12\t12\t/anime/TargetShow - 12.mkv\t1420.0\t{}\n\
         2\t99999\t3\t3\t/anime/OtherShow - 03.mkv\t1420.0\t{}\n\
         \\.\n",
        pg_hex(&zst1),
        pg_hex(&zst2)
    );

    let mut encoder = zstd::stream::Encoder::new(std::fs::File::create(&dump_path)?, 3)?;
    encoder.write_all(sql.as_bytes())?;
    encoder.finish()?;

    let cfg = BuildConfig::builder()
        .ivf_k(2)
        .dedup_l2(4)
        .min_ac_energy(15)
        .build();
    let manifest = TmidxBuilder::new(cfg).build(&dump_path, &index_dir)?;
    println!(
        "Built temp .tmidx: {} files, {} spans",
        manifest.file_count(),
        manifest.span_count()
    );

    let engine = TmidxSearchEngine::open_with_mode(&index_dir, StorageMode::Disk)?;
    let stats = engine.stats();
    println!(
        "Opened index (mode={}, ram={} B, disk={} B)",
        stats.storage_mode, stats.ram_bytes, stats.disk_bytes
    );

    let (orig_vec, queries) = extract_query_vectors(&prep, &ext, &target_png)?;
    println!(
        "Extracted CLD: hash={}, flipped_hash={}, ac_energy={}",
        orig_vec.encode_base64url(),
        orig_vec.flip_horizontal().encode_base64url(),
        orig_vec.ac_energy().get()
    );

    let resp = engine.search_vectors(&queries, &SearchOptions::default())?;
    if let Some(top) = resp.result.first() {
        println!(
            "Normal search top-1: anilist={} ep={} sim={:.4} file={}",
            top.anilist, top.episode, top.similarity, top.filename
        );
    }

    let (_, flip_queries) = extract_query_vectors(&prep, &ext, &target_flip_png)?;
    let flip_opts = SearchOptions::builder().check_flip(true).build();
    let flip_resp = engine.search_vectors(&flip_queries, &flip_opts)?;
    if let Some(top) = flip_resp.result.first() {
        println!(
            "Flipped search top-1: anilist={} ep={} sim={:.4}",
            top.anilist, top.episode, top.similarity
        );
    }

    let filter_opts = SearchOptions::builder()
        .anilist_id(Some(AnilistId::new(99999)))
        .build();
    let filter_resp = engine.search_vectors(&queries, &filter_opts)?;
    if let Some(top) = filter_resp.result.first() {
        println!(
            "Filtered search (anilist=99999) top-1: anilist={} ep={} sim={:.4}",
            top.anilist, top.episode, top.similarity
        );
    }

    Ok(())
}

fn run_live_index(args: &[String]) -> anyhow::Result<()> {
    let index_dir = Path::new(&args[1]);
    let image_path = Path::new(&args[2]);
    let mode: StorageMode = args
        .get(3)
        .map(|s| s.parse())
        .transpose()
        .map_err(|e: String| anyhow::anyhow!(e))?
        .unwrap_or(StorageMode::Disk);
    let anilist_id = args
        .get(4)
        .map(|s| s.parse::<u32>())
        .transpose()?
        .map(AnilistId::new);

    let prep = BorderAwarePreprocessor::new(PreprocessorConfig::default());
    let ext = Mpeg7CldExtractor::new();
    let engine = TmidxSearchEngine::open_with_mode(index_dir, mode)?;
    let stats = engine.stats();
    println!(
        "Index stats: {} raw frames, {} spans, mode={}, ram={} B",
        stats.raw_frame_count, stats.span_count, stats.storage_mode, stats.ram_bytes
    );

    let image_bytes = std::fs::read(image_path)?;
    let (_, queries) = extract_query_vectors(&prep, &ext, &image_bytes)?;
    let opts = SearchOptions::builder()
        .anilist_id(anilist_id)
        .check_flip(true)
        .build();
    let resp = engine.search_vectors(&queries, &opts)?;

    println!(
        "Searched {} frames in {:.2} ms:",
        resp.frame_count, resp.search_ms
    );
    for (idx, hit) in resp.result.iter().take(5).enumerate() {
        println!(
            "  #{}: {:.1}% | AniList {} | Ep {} | {:.2}s-{:.2}s | {}",
            idx + 1,
            hit.similarity * 100.0,
            hit.anilist,
            hit.episode,
            hit.from,
            hit.to,
            hit.filename
        );
    }

    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 {
        run_live_index(&args)
    } else {
        run_self_contained_demo()
    }
}

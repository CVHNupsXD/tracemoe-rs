#![forbid(unsafe_code)]

use image::{DynamicImage, ImageBuffer, Rgb};
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Arc;
use tempfile::TempDir;
use tracemoe_rs::cld::Mpeg7CldExtractor;
use tracemoe_rs::ingest::{BuildConfig, TmidxBuilder};
use tracemoe_rs::preprocess::{BorderAwarePreprocessor, CutBordersMode, PreprocessorConfig};
use tracemoe_rs::search_engine::{LocalSearchResponse, StorageMode, TmidxSearchEngine};
use tracemoe_rs::server::{ExtractResponse, HealthResponse, HttpServer};
use tracemoe_rs::traits::{FeatureExtractor, ImagePreprocessor};

fn make_gradient_frame(seed: u8) -> anyhow::Result<Vec<u8>> {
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
    DynamicImage::ImageRgb8(img).write_to(&mut png_bytes, image::ImageFormat::Png)?;
    Ok(png_bytes.into_inner())
}

fn pg_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(2 + bytes.len() * 2);
    s.push_str("\\\\x");
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

async fn query_server(
    client: &reqwest::Client,
    base_url: &str,
    image_bytes: Vec<u8>,
    secret: Option<&str>,
    anilist_id: Option<u32>,
) -> anyhow::Result<()> {
    let base = base_url.trim_end_matches('/');

    let health_resp = client.get(format!("{base}/health")).send().await?;
    anyhow::ensure!(
        health_resp.status().is_success(),
        "GET /health failed: {}",
        health_resp.status()
    );
    let health: HealthResponse = health_resp.json().await?;
    println!(
        "GET /health -> status={}, mode={}, version={}",
        health.status, health.mode, health.version
    );

    let mut extract_req = client
        .post(format!("{base}/extract?cutBorders=2"))
        .header("content-type", "image/png")
        .body(image_bytes.clone());
    if let Some(sec) = secret {
        extract_req = extract_req.header("x-tracemoe-secret", sec);
    }
    let extract_resp = extract_req.send().await?;
    anyhow::ensure!(
        extract_resp.status().is_success(),
        "POST /extract failed: {}",
        extract_resp.status()
    );
    let extracted: ExtractResponse = extract_resp.json().await?;
    println!(
        "POST /extract -> hash={}, ac_energy={}, extract_ms={:.2}",
        extracted.hash, extracted.ac_energy, extracted.extract_ms
    );

    let mut search_url = format!("{base}/search?cutBorders=2");
    if let Some(aid) = anilist_id {
        let _ = write!(search_url, "&anilistID={aid}");
    }
    let mut search_req = client
        .post(&search_url)
        .header("content-type", "image/png")
        .body(image_bytes);
    if let Some(sec) = secret {
        search_req = search_req.header("x-tracemoe-secret", sec);
    }
    let search_resp = search_req.send().await?;
    anyhow::ensure!(
        search_resp.status().is_success(),
        "POST /search failed: {}",
        search_resp.status()
    );
    let searched: LocalSearchResponse = search_resp.json().await?;
    println!(
        "POST /search -> {} hits in {:.2} ms (frameCount={})",
        searched.result.len(),
        searched.search_ms,
        searched.frame_count
    );
    for (idx, hit) in searched.result.iter().take(3).enumerate() {
        println!(
            "  #{}: {:.1}% | AniList {} | Ep {} | {}",
            idx + 1,
            hit.similarity * 100.0,
            hit.anilist,
            hit.episode,
            hit.filename
        );
    }
    Ok(())
}

async fn run_self_contained_demo() -> anyhow::Result<()> {
    let tmp = TempDir::new()?;
    let dump_path = tmp.path().join("demo_dump.sql.zst");
    let index_dir = tmp.path().join("demo.tmidx");

    let prep = Arc::new(BorderAwarePreprocessor::new(PreprocessorConfig::default()));
    let ext = Arc::new(Mpeg7CldExtractor::new());

    let target_png = make_gradient_frame(1)?;
    let other_png = make_gradient_frame(4)?;
    let v_target = ext.extract(prep.prepare(&target_png, CutBordersMode::Off)?.original());
    let v_other = ext.extract(prep.prepare(&other_png, CutBordersMode::Off)?.original());

    let zst1 = zstd::stream::encode_all(
        serde_json::to_vec(&serde_json::json!([{"time": 10.0, "vector": v_target.as_slice()}]))?
            .as_slice(),
        3,
    )?;
    let zst2 = zstd::stream::encode_all(
        serde_json::to_vec(&serde_json::json!([{"time": 25.0, "vector": v_other.as_slice()}]))?
            .as_slice(),
        3,
    )?;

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
    TmidxBuilder::new(cfg).build(&dump_path, &index_dir)?;

    let engine = Arc::new(TmidxSearchEngine::open_with_mode(
        &index_dir,
        StorageMode::Disk,
    )?);
    let secret = "demo-secret";
    let router =
        HttpServer::new(prep, ext, Some(engine), Some(secret.to_owned()), None, 48).into_router();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = reqwest::Client::builder().no_proxy().build()?;
    let res = query_server(&client, &base_url, target_png.clone(), Some(secret), None).await;
    if res.is_ok() {
        query_server(&client, &base_url, target_png, Some(secret), Some(99999)).await?;
    }
    handle.abort();
    res
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 {
        let base_url = &args[1];
        let image_bytes = std::fs::read(&args[2])?;
        let secret = args.get(3).map(String::as_str);
        let anilist_id = args.get(4).map(|s| s.parse::<u32>()).transpose()?;
        let client = reqwest::Client::builder().no_proxy().build()?;
        query_server(&client, base_url, image_bytes, secret, anilist_id).await
    } else {
        run_self_contained_demo().await
    }
}

use crate::cld::LOW_AC_ENERGY_WARN;
use crate::domain::{AnilistId, ColorLayoutVector};
use crate::preprocess::{CutBordersMode, Rect};
use crate::search_engine::{EngineStats, SearchOptions};
use crate::traits::{FeatureExtractor, ImagePreprocessor, SceneSearchEngine};
use axum::{
    body::Bytes,
    extract::{Query, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
pub struct HttpServer {
    preprocessor: Arc<dyn ImagePreprocessor>,
    extractor: Arc<dyn FeatureExtractor>,
    engine: Option<Arc<dyn SceneSearchEngine>>,
    secret: Option<String>,
    upstream_vector_url: Option<String>,
    default_nprobe: usize,
    http: reqwest::Client,
}

impl HttpServer {
    pub fn new(
        preprocessor: Arc<dyn ImagePreprocessor>,
        extractor: Arc<dyn FeatureExtractor>,
        engine: Option<Arc<dyn SceneSearchEngine>>,
        secret: Option<String>,
        upstream_vector_url: Option<String>,
        default_nprobe: usize,
    ) -> Self {
        Self {
            preprocessor,
            extractor,
            engine,
            secret: secret
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            upstream_vector_url: upstream_vector_url
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            default_nprobe,
            http: reqwest::Client::new(),
        }
    }

    pub fn into_router(self) -> Router {
        let state = Arc::new(self);
        Router::new()
            .route("/health", get(handle_health))
            .route("/extract", post(handle_extract))
            .route("/search", post(handle_search))
            .with_state(state)
    }

    fn verify_secret(&self, headers: &HeaderMap) -> bool {
        let Some(exp) = &self.secret else {
            return true;
        };
        let provided = headers
            .get("x-tracemoe-secret")
            .or_else(|| headers.get("x-api-key"))
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");

        if provided.len() != exp.len() {
            return false;
        }
        let mut diff = 0u8;
        for (a, b) in provided.bytes().zip(exp.bytes()) {
            diff |= a ^ b;
        }
        diff == 0
    }
}

#[derive(Deserialize)]
pub struct SearchQuery {
    #[serde(rename = "cutBorders")]
    pub cut_borders: Option<String>,
    #[serde(rename = "anilistID")]
    pub anilist_id: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    pub status: String,
    pub mode: String,
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<EngineStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExtractResponse {
    pub vector: Vec<u8>,
    pub hash: String,
    pub flipped_hash: String,
    pub ac_energy: u32,
    pub low_confidence_warning: bool,
    pub cut_vector: Option<Vec<u8>>,
    pub cut_hash: Option<String>,
    pub crop_rect: Option<Rect>,
    pub extract_ms: f64,
}

async fn handle_health(State(state): State<Arc<HttpServer>>) -> impl IntoResponse {
    if let Some(engine) = &state.engine {
        let stats = engine.stats();
        return Json(HealthResponse {
            status: "ok".to_owned(),
            mode: "local-index".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            stats: Some(stats),
        });
    }
    let mode = if state.upstream_vector_url.is_some() {
        "inference+upstream-vector"
    } else {
        "inference-only"
    };
    Json(HealthResponse {
        status: "ok".to_owned(),
        mode: mode.to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        stats: None,
    })
}

async fn handle_extract(
    State(state): State<Arc<HttpServer>>,
    headers: HeaderMap,
    Query(q): Query<SearchQuery>,
    body: Bytes,
) -> impl IntoResponse {
    if !state.verify_secret(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    let mode = match q.cut_borders.as_deref() {
        Some("0") => CutBordersMode::Off,
        Some("2") => CutBordersMode::Dual,
        _ => CutBordersMode::Auto,
    };

    let t0 = Instant::now();
    let pair = match state.preprocessor.prepare(&body, mode) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": e.to_string()})),
            )
                .into_response();
        }
    };

    let orig_vec = state.extractor.extract(pair.original());
    let orig_hash = orig_vec.encode_base64url();
    let flipped_hash = orig_vec.flip_horizontal().encode_base64url();
    let energy = orig_vec.ac_energy().get();

    let (cut_vector, cut_hash, crop_rect) = if let Some(cut) = pair.cut() {
        let cv = state.extractor.extract(cut);
        let ch = cv.encode_base64url();
        (Some(cv.as_slice().to_vec()), Some(ch), cut.crop_rect())
    } else {
        (None, None, None)
    };

    let extract_ms = t0.elapsed().as_secs_f64() * 1000.0;
    (
        StatusCode::OK,
        Json(ExtractResponse {
            vector: orig_vec.as_slice().to_vec(),
            hash: orig_hash,
            flipped_hash,
            ac_energy: energy,
            low_confidence_warning: energy < LOW_AC_ENERGY_WARN,
            cut_vector,
            cut_hash,
            crop_rect,
            extract_ms,
        }),
    )
        .into_response()
}

async fn handle_search(
    State(state): State<Arc<HttpServer>>,
    headers: HeaderMap,
    Query(q): Query<SearchQuery>,
    body: Bytes,
) -> impl IntoResponse {
    if !state.verify_secret(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({"error": "unauthorized"})),
        )
            .into_response();
    }

    let mode = match q.cut_borders.as_deref() {
        Some("0") => CutBordersMode::Off,
        Some("2") => CutBordersMode::Dual,
        _ => CutBordersMode::Auto,
    };

    let pair = match state.preprocessor.prepare(&body, mode) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": e.to_string()})),
            )
                .into_response();
        }
    };

    let orig_vec = state.extractor.extract(pair.original());
    let mut queries: Vec<ColorLayoutVector> = vec![orig_vec];
    if let Some(cut) = pair.cut() {
        let cut_vec = state.extractor.extract(cut);
        // Guard against cropping into a dark/flat UI region when the original frame has real texture
        if !(cut_vec.ac_energy().get() < LOW_AC_ENERGY_WARN
            && orig_vec.ac_energy().get() >= LOW_AC_ENERGY_WARN)
            && cut_vec != orig_vec
        {
            queries.push(cut_vec);
        }
    }

    if let Some(engine) = &state.engine {
        let engine_clone = Arc::clone(engine);
        let opts = SearchOptions::builder()
            .nprobe(state.default_nprobe)
            .anilist_id(q.anilist_id.map(AnilistId::new))
            .build();
        let res =
            tokio::task::spawn_blocking(move || engine_clone.search_vectors(&queries, &opts)).await;

        return match res {
            Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
            Ok(Err(e)) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": e.to_string()})),
            )
                .into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": e.to_string()})),
            )
                .into_response(),
        };
    }

    let primary = queries.last().unwrap_or(&orig_vec);
    let hash = primary.encode_base64url();

    let Some(upstream) = &state.upstream_vector_url else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": "local .tmidx index not loaded; pass --index <DIR> or --upstream-vector-url https://api.trace.moe",
                "hash": hash,
                "vector": primary.as_slice().to_vec(),
            })),
        )
            .into_response();
    };

    let mut url = format!("{}/search?vector={}", upstream.trim_end_matches('/'), hash);
    if let Some(aid) = q.anilist_id {
        url.push_str(&format!("&anilistID={aid}"));
    }

    match state.http.get(&url).send().await {
        Ok(resp) => {
            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            match resp.text().await {
                Ok(text) => (status, [("content-type", "application/json")], text).into_response(),
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(serde_json::json!({"error": e.to_string()})),
                )
                    .into_response(),
            }
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cld::Mpeg7CldExtractor;
    use crate::preprocess::{BorderAwarePreprocessor, PreprocessorConfig};

    #[test]
    fn test_constant_time_secret_check() {
        let srv = HttpServer::new(
            Arc::new(BorderAwarePreprocessor::new(PreprocessorConfig::default())),
            Arc::new(Mpeg7CldExtractor::new()),
            None,
            Some("my-secret".to_owned()),
            None,
            48,
        );
        let mut headers = HeaderMap::new();
        if let Ok(val) = "my-secret".parse() {
            headers.insert("x-tracemoe-secret", val);
        }
        assert!(srv.verify_secret(&headers));

        let mut bad = HeaderMap::new();
        if let Ok(val) = "wrong-sec".parse() {
            bad.insert("x-tracemoe-secret", val);
        }
        assert!(!srv.verify_secret(&bad));
    }
}

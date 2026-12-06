use crate::cld::CldError;
use crate::domain::{ColorLayoutVector, FrameSpan, RawFrame};
use crate::preprocess::{CutBordersMode, PreparedFrame, PreparedPair, PreprocessError};
use crate::search_engine::{EngineError, EngineStats, LocalSearchResponse, SearchOptions};
use crate::tmidx::{PQ_K, PQ_M};

/// Extracts compact visual descriptors from a prepared RGB frame.
pub trait FeatureExtractor: Send + Sync {
    fn extract(&self, frame: &PreparedFrame) -> ColorLayoutVector;
    fn name(&self) -> &'static str;
}

/// Decodes, resizes, flattens, and optionally crops letterbox/pillarbox borders.
pub trait ImagePreprocessor: Send + Sync {
    fn prepare(&self, bytes: &[u8], mode: CutBordersMode) -> Result<PreparedPair, PreprocessError>;
}

/// Deduplicates sequential video frames into compact temporal spans.
pub trait FrameDeduplicator: Send + Sync {
    fn deduplicate(&self, frames: &[RawFrame]) -> Vec<FrameSpan>;

    fn deduplicate_into(&self, frames: &[RawFrame], out: &mut Vec<FrameSpan>) {
        out.clear();
        out.extend(self.deduplicate(frames));
    }
}

/// Parses serialized frame descriptors (e.g. trace.moe JSON payload) into `RawFrame`s without per-frame heap allocations.
pub trait FrameParser: Send + Sync {
    fn parse_frames(&self, json_bytes: &[u8], out: &mut Vec<RawFrame>) -> bool;
}

/// Assigns a 33-D CLD vector to its nearest IVF centroid.
pub trait CentroidAssigner: Send + Sync {
    fn nearest(&self, v: &[u8; crate::cld::CLD_DIM]) -> usize;
    fn num_centroids(&self) -> usize;
}

/// Computes perceptual or Euclidean distance between two CLD vectors.
pub trait DistanceMetric: Send + Sync {
    fn distance(&self, a: &ColorLayoutVector, b: &ColorLayoutVector) -> f64;
}

/// Quantizes residual vectors and builds Asymmetric Distance Computation (ADC) lookup tables.
pub trait VectorQuantizer: Send + Sync {
    fn encode_residual(&self, residual: &[f32; 33]) -> [u8; PQ_M];
    fn build_adc_lut(&self, query_residual: &[f32; 33]) -> [[f32; PQ_K]; PQ_M];
}

/// Executes nearest-neighbor anime scene searches against an indexed corpus.
pub trait SceneSearchEngine: Send + Sync {
    fn search_vectors(
        &self,
        queries: &[ColorLayoutVector],
        opts: &SearchOptions,
    ) -> Result<LocalSearchResponse, EngineError>;
    fn stats(&self) -> EngineStats;
}

pub type DynExtractorResult = Result<ColorLayoutVector, CldError>;

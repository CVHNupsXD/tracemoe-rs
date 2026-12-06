use crate::cld::l2_squared_u32;
use crate::domain::{FrameSpan, RawFrame};
use crate::traits::FrameDeduplicator;

/// Stock `milvus-load.ts` exact-only 2-second deduplicator.
#[derive(Debug, Default, Clone, Copy)]
pub struct ExactWindowDeduplicator;

impl FrameDeduplicator for ExactWindowDeduplicator {
    fn deduplicate(&self, frames: &[RawFrame]) -> Vec<FrameSpan> {
        let mut out: Vec<FrameSpan> = Vec::with_capacity(frames.len());
        for cur in frames {
            let start = out.len().saturating_sub(50);
            let is_dup = out[start..]
                .iter()
                .rev()
                .any(|prev| (cur.time() - prev.from_sec()) < 2.0 && prev.vector() == cur.vector());
            if !is_dup {
                out.push(FrameSpan::new(cur.time(), cur.time(), *cur.vector()));
            }
        }
        out
    }
}

/// Epsilon temporal span deduplicator: merges consecutive frames within `window_sec`
/// whose unweighted CLD L2^2 distance is `<= max_l2_sq` into `[from, to]` spans.
#[derive(Debug, Clone, Copy)]
pub struct EpsilonSpanDeduplicator {
    max_l2_sq: u32,
    window_sec: f32,
    min_ac_energy: u32,
}

impl EpsilonSpanDeduplicator {
    pub const fn new(max_l2_sq: u32, window_sec: f32, min_ac_energy: u32) -> Self {
        Self {
            max_l2_sq,
            window_sec,
            min_ac_energy,
        }
    }

    #[inline]
    pub fn push_online(
        &self,
        time: f32,
        vec: crate::domain::ColorLayoutVector,
        spans: &mut Vec<FrameSpan>,
    ) {
        if vec.ac_energy().get() < self.min_ac_energy {
            return;
        }
        if let Some(last) = spans.last_mut() {
            if (time - last.from_sec()) <= self.window_sec
                && l2_squared_u32(last.vector().as_array(), vec.as_array()).get() <= self.max_l2_sq
            {
                last.extend_to(time);
                return;
            }
        }
        spans.push(FrameSpan::new(time, time, vec));
    }
}

impl FrameDeduplicator for EpsilonSpanDeduplicator {
    fn deduplicate(&self, frames: &[RawFrame]) -> Vec<FrameSpan> {
        let mut spans = Vec::with_capacity(frames.len() / 2 + 1);
        self.deduplicate_into(frames, &mut spans);
        spans
    }

    fn deduplicate_into(&self, frames: &[RawFrame], spans: &mut Vec<FrameSpan>) {
        spans.clear();
        for cur in frames {
            self.push_online(cur.time(), *cur.vector(), spans);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cld::CLD_DIM;
    use crate::domain::ColorLayoutVector;

    #[test]
    fn test_epsilon_dedup_merges_1lsb_jitter_and_filters_dark_frames() {
        let mut v1 = [16u8; CLD_DIM];
        v1[0] = 30;
        v1[1] = 22; // ac_energy = 36
        let mut v2 = v1;
        v2[2] = 17; // +1 LSB jitter (L2^2 = 1)
        let mut v_dark = [16u8; CLD_DIM];
        v_dark[0] = 2; // ac_energy = 0

        let frames = vec![
            RawFrame::new(1.0, ColorLayoutVector::new(v1)),
            RawFrame::new(1.5, ColorLayoutVector::new(v2)),
            RawFrame::new(1.8, ColorLayoutVector::new(v_dark)),
        ];

        assert_eq!(ExactWindowDeduplicator.deduplicate(&frames).len(), 3);
        let spans = EpsilonSpanDeduplicator::new(2, 2.0, 15).deduplicate(&frames);
        assert_eq!(spans.len(), 1);
        assert!((spans[0].from_sec() - 1.0).abs() < 1e-4);
        assert!((spans[0].to_sec() - 1.5).abs() < 1e-4);
    }
}

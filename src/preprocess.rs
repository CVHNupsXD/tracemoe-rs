use crate::define_config_builder;
use crate::traits::ImagePreprocessor;
use image::{imageops::FilterType, DynamicImage, GenericImageView, Rgba};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutBordersMode {
    Off = 0,
    Auto = 1,
    Dual = 2,
}

impl CutBordersMode {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            2 => Self::Dual,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl Rect {
    pub const fn x(self) -> u32 {
        self.x
    }
    pub const fn y(self) -> u32 {
        self.y
    }
    pub const fn width(self) -> u32 {
        self.width
    }
    pub const fn height(self) -> u32 {
        self.height
    }
}

#[derive(Debug, Clone)]
pub struct PreparedFrame {
    rgb: Vec<u8>,
    width: u32,
    height: u32,
    crop_rect: Option<Rect>,
}

impl PreparedFrame {
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }
    pub const fn width(&self) -> u32 {
        self.width
    }
    pub const fn height(&self) -> u32 {
        self.height
    }
    pub const fn crop_rect(&self) -> Option<Rect> {
        self.crop_rect
    }
}

#[derive(Debug, Clone)]
pub struct PreparedPair {
    original: PreparedFrame,
    cut: Option<PreparedFrame>,
}

impl PreparedPair {
    pub const fn original(&self) -> &PreparedFrame {
        &self.original
    }
    pub const fn cut(&self) -> Option<&PreparedFrame> {
        self.cut.as_ref()
    }
}

#[derive(Debug, Error)]
pub enum PreprocessError {
    #[error("failed to decode image: {0}")]
    Decode(#[from] image::ImageError),
    #[error("image has zero dimensions")]
    ZeroDimensions,
}

define_config_builder! {
    /// Configuration for `BorderAwarePreprocessor`.
    pub struct PreprocessorConfig -> PreprocessorConfigBuilder {
        max_dim: u32 = 320,
        color_tolerance: u8 = 10,
        aspect_threshold: f64 = 0.05,
    }
}

#[derive(Debug, Clone, Default)]
pub struct BorderAwarePreprocessor {
    config: PreprocessorConfig,
}

impl BorderAwarePreprocessor {
    pub const fn new(config: PreprocessorConfig) -> Self {
        Self { config }
    }
}

impl ImagePreprocessor for BorderAwarePreprocessor {
    fn prepare(&self, bytes: &[u8], mode: CutBordersMode) -> Result<PreparedPair, PreprocessError> {
        let img = image::load_from_memory(bytes)?;
        let (orig_w, orig_h) = img.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Err(PreprocessError::ZeroDimensions);
        }

        let max_dim = *self.config.max_dim();
        let resized = if orig_w > max_dim || orig_h > max_dim {
            img.resize(max_dim, max_dim, FilterType::Lanczos3)
        } else {
            img
        };

        let (rgb, w, h) = flatten_rgb_on_black(&resized);
        let original = PreparedFrame {
            rgb: rgb.clone(),
            width: w,
            height: h,
            crop_rect: None,
        };

        if mode == CutBordersMode::Off {
            return Ok(PreparedPair {
                original,
                cut: None,
            });
        }

        let should_crop = match mode {
            CutBordersMode::Auto => {
                get_nearest_aspect_ratio(w, h, *self.config.aspect_threshold()).is_none()
            }
            CutBordersMode::Dual => true,
            CutBordersMode::Off => false,
        };

        if !should_crop {
            return Ok(PreparedPair {
                original,
                cut: None,
            });
        }

        let detected = get_video_frame_rect(&rgb, w, h, *self.config.color_tolerance());
        let snapped = snap_rect_to_nearest_aspect_ratio(detected, w, h);
        if snapped.x == 0 && snapped.y == 0 && snapped.width == w && snapped.height == h {
            return Ok(PreparedPair {
                original,
                cut: None,
            });
        }

        let cropped = resized.crop_imm(snapped.x, snapped.y, snapped.width, snapped.height);
        let (cut_rgb, cw, ch) = flatten_rgb_on_black(&cropped);

        Ok(PreparedPair {
            original,
            cut: Some(PreparedFrame {
                rgb: cut_rgb,
                width: cw,
                height: ch,
                crop_rect: Some(snapped),
            }),
        })
    }
}

fn flatten_rgb_on_black(img: &DynamicImage) -> (Vec<u8>, u32, u32) {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for Rgba([r, g, b, a]) in rgba.pixels() {
        if *a == 255 {
            rgb.push(*r);
            rgb.push(*g);
            rgb.push(*b);
        } else if *a == 0 {
            rgb.extend_from_slice(&[0, 0, 0]);
        } else {
            let alpha = u16::from(*a) + 1;
            rgb.push(((u16::from(*r) * alpha) >> 8) as u8);
            rgb.push(((u16::from(*g) * alpha) >> 8) as u8);
            rgb.push(((u16::from(*b) * alpha) >> 8) as u8);
        }
    }
    (rgb, w, h)
}

fn get_video_frame_rect(data: &[u8], width: u32, height: u32, color_tol: u8) -> Rect {
    let w = width as usize;
    let h = height as usize;
    let is_dark = |x: usize, y: usize| -> bool {
        let i = (y * w + x) * 3;
        data[i] <= color_tol && data[i + 1] <= color_tol && data[i + 2] <= color_tol
    };
    let is_row_dark = |y: usize| -> bool {
        let dark = (0..w).filter(|&x| is_dark(x, y)).count();
        (dark as f64) > (w as f64) * 0.95
    };
    let is_col_dark = |x: usize| -> bool {
        let dark = (0..h).filter(|&y| is_dark(x, y)).count();
        (dark as f64) > (h as f64) * 0.95
    };

    let cx = w / 2;
    let cy = h / 2;
    let (mut top, mut bottom, mut left, mut right);
    if is_dark(cx, cy) {
        top = 0;
        bottom = h - 1;
        left = 0;
        right = w - 1;
        while top < h && is_row_dark(top) {
            top += 1;
        }
        while bottom > top && is_row_dark(bottom) {
            bottom -= 1;
        }
        while left < w && is_col_dark(left) {
            left += 1;
        }
        while right > left && is_col_dark(right) {
            right -= 1;
        }
    } else {
        top = cy;
        bottom = cy;
        left = cx;
        right = cx;
        while top > 0 && !is_row_dark(top - 1) {
            top -= 1;
        }
        while bottom < h - 1 && !is_row_dark(bottom + 1) {
            bottom += 1;
        }
        while left > 0 && !is_col_dark(left - 1) {
            left -= 1;
        }
        while right < w - 1 && !is_col_dark(right + 1) {
            right += 1;
        }
    }

    Rect {
        x: left as u32,
        y: top as u32,
        width: (right.saturating_sub(left) + 1).max(1) as u32,
        height: (bottom.saturating_sub(top) + 1).max(1) as u32,
    }
}

fn get_nearest_aspect_ratio(width: u32, height: u32, threshold: f64) -> Option<f64> {
    let targets = [4.0 / 3.0, 16.0 / 9.0, 21.0 / 9.0];
    let ratio = f64::from(width) / f64::from(height.max(1));
    let mut best = None;
    let mut min_diff = f64::INFINITY;
    for t in targets {
        let d = (ratio - t).abs();
        if d < min_diff {
            min_diff = d;
            best = Some(t);
        }
    }
    if min_diff <= threshold {
        best
    } else {
        None
    }
}

fn snap_rect_to_nearest_aspect_ratio(rect: Rect, max_w: u32, max_h: u32) -> Rect {
    let targets = [4.0 / 3.0, 16.0 / 9.0, 21.0 / 9.0];
    let cur = f64::from(rect.width) / f64::from(rect.height.max(1));
    let mut best_r = targets[0];
    let mut min_diff = (cur - best_r).abs();
    for &t in &targets[1..] {
        let d = (cur - t).abs();
        if d < min_diff {
            min_diff = d;
            best_r = t;
        }
    }

    let mut w = f64::from(rect.width);
    let mut h = f64::from(rect.height);
    if w / best_r > h {
        w = h * best_r;
    } else {
        h = w / best_r;
    }
    w = w.max(10.0).min(f64::from(max_w));
    h = h.max(10.0).min(f64::from(max_h));

    let cx = f64::from(rect.x) + f64::from(rect.width) / 2.0;
    let cy = f64::from(rect.y) + f64::from(rect.height) / 2.0;
    let x = (cx - w / 2.0).clamp(0.0, f64::from(max_w) - w);
    let y = (cy - h / 2.0).clamp(0.0, f64::from(max_h) - h);

    Rect {
        x: x.round() as u32,
        y: y.round() as u32,
        width: (w.round() as u32).max(1).min(max_w),
        height: (h.round() as u32).max(1).min(max_h),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn test_cut_borders_strips_letterbox() {
        let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(160, 160);
        for y in 40..120 {
            for x in 0..160 {
                img.put_pixel(x, y, Rgb([200, 120, 80]));
            }
        }
        let mut buf = std::io::Cursor::new(Vec::new());
        assert!(DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .is_ok());

        let prep = BorderAwarePreprocessor::default();
        let pair = prep.prepare(buf.get_ref(), CutBordersMode::Auto);
        assert!(pair.is_ok());
        if let Ok(p) = pair {
            assert!(p.cut().is_some());
            if let Some(cut) = p.cut() {
                assert!(cut.height() < 120);
            }
        }
    }
}

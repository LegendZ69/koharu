//! The inpainters, and how each redraws a window: LaMa under the mask, the
//! edit models all of it. Each returns what it drew; the redraw fits it back
//! to the window the same way for all of them.

use anyhow::Context as _;
use image::{DynamicImage, GrayImage, RgbImage, imageops};
use koharu_ml::{
    Canceller,
    flux3_klein::{self, Flux3Klein},
    ideogram4_6::{self, Ideogram46},
    lama::{self, Lama},
    qwen_image::{self, QwenImage},
    qwen_image_uncensored::{self, QwenImageUncensored},
};
use koharu_runtime::Device;
use serde::{Deserialize, Serialize};
use strum::{Display, VariantArray};

/// The inpainters, by id in the section and by name.
#[derive(
    Clone, Copy, Debug, Default, Display, Eq, Hash, PartialEq, Serialize, Deserialize, VariantArray,
)]
#[serde(rename_all = "kebab-case")]
#[derive(specta::Type)]
pub enum Inpainter {
    #[default]
    #[strum(to_string = "LaMa")]
    Lama,
    #[strum(to_string = "FLUX.3 Klein")]
    Flux3Klein,
    #[strum(to_string = "Qwen-Image 2.1 Turbo")]
    QwenImage,
    #[strum(to_string = "Qwen-Image 2.1 Uncensored")]
    QwenImageUncensored,
    #[serde(rename = "ideogram-4.6")]
    #[strum(to_string = "Ideogram 4.6 dev")]
    Ideogram46,
}

/// An inpainter, loaded.
pub(super) type Model = Box<dyn Inpaint + Send>;

pub(super) trait Inpaint {
    /// `image` redrawn where `mask` is set, after `prompt`, which may be
    /// blank, as the model drew it: an edit model on its own grid, and all of
    /// it.
    fn inference(
        &self,
        image: &RgbImage,
        mask: &GrayImage,
        prompt: &str,
    ) -> anyhow::Result<RgbImage>;

    /// Whether it's a generative edit model, which redraws the whole image
    /// rather than only the mask, so all of what it drew is worth keeping.
    fn generative(&self) -> bool {
        false
    }

    /// The longest side of a window it redraws in one pass.
    fn pass(&self) -> u32 {
        u32::MAX
    }

    /// What stops a redraw under way, for a model that can be stopped.
    fn canceller(&self) -> Option<Canceller> {
        None
    }
}

impl Inpaint for Lama {
    fn inference(
        &self,
        image: &RgbImage,
        mask: &GrayImage,
        // It takes no prompt.
        _: &str,
    ) -> anyhow::Result<RgbImage> {
        Lama::inference(self, &DynamicImage::ImageRgb8(image.clone()), mask)
    }

    /// Past it LaMa crops around each masked region and runs once for each.
    fn pass(&self) -> u32 {
        lama::WHOLE
    }
}

impl Inpaint for Flux3Klein {
    /// An edit of the window, its only reference, as Black Forest Labs and
    /// stable-diffusion.cpp publish the model's editing; neither inpaints it.
    /// It edits the window at its own size, at most a megapixel rather than
    /// upstream's 4, as the other edit models do: 1.7 took a 6 GB GPU holding
    /// the other models two to three minutes a step (koharu-rs/koharu#2046).
    fn inference(
        &self,
        image: &RgbImage,
        // An edit finds the lettering itself.
        _: &GrayImage,
        prompt: &str,
    ) -> anyhow::Result<RgbImage> {
        Flux3Klein::generate(
            self,
            &[DynamicImage::ImageRgb8(image.clone())],
            prompt,
            &flux3_klein::GenerateOptions {
                max_reference_pixels: 1024 * 1024,
                ..flux3_klein::GenerateOptions::default()
            },
        )?
        .into_iter()
        .next()
        .context("FLUX.3 Image Klein returned no image")
    }

    fn generative(&self) -> bool {
        true
    }

    fn canceller(&self) -> Option<Canceller> {
        Some(Flux3Klein::canceller(self))
    }
}

impl Inpaint for QwenImage {
    /// An edit of the window, its one condition image, on Turbo's 8 sigmas,
    /// as Qwen publishes the model's editing; it has no inpainting pipeline.
    /// It edits the window at its own size, at most a megapixel, as FLUX.3
    /// does and as ComfyUI's Qwen-Image 2.1 edit template keeps a reference.
    fn inference(
        &self,
        image: &RgbImage,
        // An edit finds the lettering itself.
        _: &GrayImage,
        prompt: &str,
    ) -> anyhow::Result<RgbImage> {
        let (fitted, output_resolution) = fit_qwen(image);
        let options = qwen_image::Options {
            output_resolution,
            ..qwen_image::Options::default()
        };
        let edited =
            QwenImage::generate(self, prompt, &[DynamicImage::ImageRgb8(fitted)], &options)?
                .into_iter()
                .next()
                .context("Qwen-Image 2.1 Turbo returned no image")?;
        Ok(DynamicImage::ImageRgba8(edited).into_rgb8())
    }

    fn generative(&self) -> bool {
        true
    }

    fn canceller(&self) -> Option<Canceller> {
        Some(QwenImage::canceller(self))
    }
}

impl Inpaint for QwenImageUncensored {
    /// An edit of the window, its one condition image, in the Turbo LoRA's 8
    /// steps, as Qwen-Image 2.1 Turbo edits it.
    fn inference(
        &self,
        image: &RgbImage,
        // An edit finds the lettering itself.
        _: &GrayImage,
        prompt: &str,
    ) -> anyhow::Result<RgbImage> {
        let (fitted, output_resolution) = fit_qwen(image);
        let options = qwen_image_uncensored::Options {
            output_resolution,
            ..qwen_image_uncensored::Options::default()
        };
        let edited = QwenImageUncensored::generate(
            self,
            prompt,
            &[DynamicImage::ImageRgb8(fitted)],
            &options,
        )?
        .into_iter()
        .next()
        .context("Qwen-Image 2.1 Uncensored returned no image")?;
        Ok(DynamicImage::ImageRgba8(edited).into_rgb8())
    }

    fn generative(&self) -> bool {
        true
    }

    fn canceller(&self) -> Option<Canceller> {
        Some(QwenImageUncensored::canceller(self))
    }
}

impl Inpaint for Ideogram46 {
    /// An edit of the window, its one reference, as Ideogram publishes the
    /// model's editing; it has no inpainting pipeline. It edits the window at
    /// its own size, at most a megapixel as Qwen-Image 2.1 Turbo does rather
    /// than upstream's 16: a window's tokens grow with its area, and their
    /// attention with its square. The edit comes back at the window's size,
    /// as upstream returns one at its reference's.
    ///
    /// Windows clamped to a small panel (e.g. a 4-koma strip shorter than
    /// 256 px) or an extreme aspect ratio (> 6:1) are adapted into Ideogram's
    /// supported domain before calling `generate`, then cropped/resized back.
    fn inference(
        &self,
        image: &RgbImage,
        // An edit finds the lettering itself.
        _: &GrayImage,
        prompt: &str,
    ) -> anyhow::Result<RgbImage> {
        let (fitted, padded) = fit_ideogram(image);
        let edited = Ideogram46::generate(
            self,
            prompt,
            &[DynamicImage::ImageRgb8(fitted)],
            &ideogram4_6::Options {
                max_reference_pixels: IDEOGRAM_MAX_PIXELS,
                ..ideogram4_6::Options::default()
            },
        )?;
        Ok(match padded {
            Some(pad) => unpad_ideogram(&edited, pad),
            None => edited,
        })
    }

    fn generative(&self) -> bool {
        true
    }

    fn canceller(&self) -> Option<Canceller> {
        Some(Ideogram46::canceller(self))
    }
}

const IDEOGRAM_MAX_PIXELS: u64 = 1024 * 1024;
const IDEOGRAM_REFERENCE_MULTIPLE: u32 = 32;
const IDEOGRAM_MIN_SIDE: u32 = 256;
const IDEOGRAM_MAX_SIDE: u32 = 8192;
const IDEOGRAM_MAX_ASPECT: u32 = 6;

const QWEN_MULTIPLE: u32 = 32;
const QWEN_MAX_SIDE: u32 = 1024;

/// Tracks reflection padding applied to bring an extreme-aspect window into
/// Ideogram's `<= 6:1` ratio before inference so the output can be cropped
/// cleanly back to the original window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PadRegion {
    padded_width: u32,
    padded_height: u32,
    left: u32,
    top: u32,
    width: u32,
    height: u32,
}

/// Mirrors `ideogram4_6`'s `snap` and `check` at `IDEOGRAM_MAX_PIXELS`.
fn ideogram_snapped_valid(width: u32, height: u32) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let scale = (IDEOGRAM_MAX_PIXELS as f64 / (f64::from(width) * f64::from(height)))
        .sqrt()
        .min(1.0);
    let snap = |length: u32| {
        ((f64::from(length) * scale) as u32 / IDEOGRAM_REFERENCE_MULTIPLE
            * IDEOGRAM_REFERENCE_MULTIPLE)
            .max(IDEOGRAM_REFERENCE_MULTIPLE)
    };
    let (sw, sh) = (snap(width), snap(height));
    let (short, long) = (sw.min(sh), sw.max(sh));
    short >= IDEOGRAM_MIN_SIDE && long <= IDEOGRAM_MAX_SIDE && long <= IDEOGRAM_MAX_ASPECT * short
}

/// Uniformly scales `(width, height)` up so its shorter side is at least `min_side`.
fn upscale_min_side(width: u32, height: u32, min_side: u32) -> (u32, u32) {
    let short = width.min(height);
    if short >= min_side {
        return (width, height);
    }
    let scale = f64::from(min_side) / f64::from(short);
    if width <= height {
        (min_side, (f64::from(height) * scale).ceil() as u32)
    } else {
        ((f64::from(width) * scale).ceil() as u32, min_side)
    }
}

/// Adapts `image` so `Ideogram46::generate` accepts it at `IDEOGRAM_MAX_PIXELS`.
/// Already-valid windows pass through untouched; short windows with normal
/// aspect ratios upscale cleanly to `min_side = 256`; only extreme-aspect
/// windows reflect-pad the shorter side to `<= 5:1` and record the crop box.
fn fit_ideogram(image: &RgbImage) -> (RgbImage, Option<PadRegion>) {
    let (w, h) = image.dimensions();
    if ideogram_snapped_valid(w, h) {
        return (image.clone(), None);
    }
    let (scaled_w, scaled_h) = upscale_min_side(w, h, IDEOGRAM_MIN_SIDE);
    if ideogram_snapped_valid(scaled_w, scaled_h) {
        let resized = imageops::resize(image, scaled_w, scaled_h, imageops::FilterType::Lanczos3);
        return (resized, None);
    }
    // Extreme aspect ratio (or boundary rounding above 6:1): reflect-pad the
    // shorter side to at least `ceil(long / 5)` so snapping to 32 px multiples
    // at 1 MP always stays within `6:1` and `>= 256` per side.
    let (padded_width, padded_height) = if w >= h {
        (w, h.max(w.div_ceil(IDEOGRAM_MAX_ASPECT - 1)))
    } else {
        (w.max(h.div_ceil(IDEOGRAM_MAX_ASPECT - 1)), h)
    };
    let (padded, left, top) = reflect_pad(image, padded_width, padded_height);
    let region = PadRegion {
        padded_width,
        padded_height,
        left,
        top,
        width: w,
        height: h,
    };
    let (final_w, final_h) = upscale_min_side(padded_width, padded_height, IDEOGRAM_MIN_SIDE);
    let fitted = if (final_w, final_h) == (padded_width, padded_height) {
        padded
    } else {
        imageops::resize(&padded, final_w, final_h, imageops::FilterType::Lanczos3)
    };
    (fitted, Some(region))
}

fn unpad_ideogram(edited: &RgbImage, pad: PadRegion) -> RgbImage {
    if edited.dimensions() == (pad.padded_width, pad.padded_height) {
        imageops::crop_imm(edited, pad.left, pad.top, pad.width, pad.height).to_image()
    } else {
        let restored = imageops::resize(
            edited,
            pad.padded_width,
            pad.padded_height,
            imageops::FilterType::Lanczos3,
        );
        imageops::crop_imm(&restored, pad.left, pad.top, pad.width, pad.height).to_image()
    }
}

/// Centers `image` inside a `width` × `height` canvas filled by mirroring its
/// pixels (matching `flux3_klein::processor::reflect_fill`).
fn reflect_pad(image: &RgbImage, width: u32, height: u32) -> (RgbImage, u32, u32) {
    let left = (width - image.width()) / 2;
    let top = (height - image.height()) / 2;
    let source = |position: i64, size: u32| -> u32 {
        let size = i64::from(size);
        if size <= 1 {
            return 0;
        }
        let period = 2 * size - 2;
        let position = position.rem_euclid(period);
        (if position < size {
            position
        } else {
            period - position
        }) as u32
    };
    let canvas = RgbImage::from_fn(width, height, |x, y| {
        *image.get_pixel(
            source(i64::from(x) - i64::from(left), image.width()),
            source(i64::from(y) - i64::from(top), image.height()),
        )
    });
    (canvas, left, top)
}

/// Computes `QwenImage` / `QwenImageUncensored`'s `output_resolution` and
/// upscales tiny windows whose shorter side would round down to 0 on the
/// 32-pixel latent grid (`<= 16 px`).
fn fit_qwen(image: &RgbImage) -> (RgbImage, u32) {
    let (w, h) = image.dimensions();
    let (fitted_w, fitted_h) = upscale_min_side(w, h, QWEN_MULTIPLE);
    let fitted = if (fitted_w, fitted_h) == (w, h) {
        image.clone()
    } else {
        imageops::resize(image, fitted_w, fitted_h, imageops::FilterType::Lanczos3)
    };
    let side = (f64::from(fitted_w) * f64::from(fitted_h)).sqrt();
    let output_resolution = (side.min(f64::from(QWEN_MAX_SIDE)).round() as u32).max(QWEN_MULTIPLE);
    (fitted, output_resolution)
}

pub(super) async fn load(model: Inpainter, device: &'static Device) -> anyhow::Result<Model> {
    Ok(match model {
        Inpainter::Lama => Box::new(Lama::load(device).await?),
        Inpainter::Flux3Klein => Box::new(Flux3Klein::load(device).await?),
        Inpainter::QwenImage => Box::new(QwenImage::load(device).await?),
        Inpainter::QwenImageUncensored => Box::new(QwenImageUncensored::load(device).await?),
        Inpainter::Ideogram46 => Box::new(Ideogram46::load(device).await?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ideogram_fit_keeps_valid_windows_and_adapts_small_or_narrow_ones() {
        // Already valid windows pass through unmodified.
        for (w, h) in [(346, 318), (512, 512), (1024, 1024), (1600, 1200)] {
            let img = RgbImage::new(w, h);
            let (fitted, pad) = fit_ideogram(&img);
            assert_eq!(fitted.dimensions(), (w, h));
            assert_eq!(pad, None);
            assert!(ideogram_snapped_valid(fitted.width(), fitted.height()));
        }

        // Short panel window (like panel 3 of `1.jpg`: 324x235) scales up without padding.
        for (w, h) in [(324, 235), (324, 255), (128, 128), (64, 128)] {
            let img = RgbImage::new(w, h);
            let (fitted, pad) = fit_ideogram(&img);
            assert_eq!(pad, None);
            assert!(
                ideogram_snapped_valid(fitted.width(), fitted.height()),
                "failed for {w}x{h} -> {:?}",
                fitted.dimensions()
            );
        }

        // Extreme aspect-ratio windows (and 6:1 rounding boundary 2400x410) reflect-pad and crop back cleanly.
        for (w, h) in [(2400, 410), (1200, 150), (150, 1200), (800, 40), (1, 20)] {
            let img = RgbImage::new(w, h);
            let (fitted, pad) = fit_ideogram(&img);
            let pad = pad.expect("extreme aspect ratio requires padding");
            assert!(
                ideogram_snapped_valid(fitted.width(), fitted.height()),
                "failed for {w}x{h} -> {:?}",
                fitted.dimensions()
            );
            let unpadded = unpad_ideogram(&fitted, pad);
            assert_eq!(unpadded.dimensions(), (w, h));
        }
    }

    #[test]
    fn qwen_fit_prevents_zero_snapped_sides_on_tiny_windows() {
        for (w, h) in [(16, 16), (400, 12), (12, 400), (324, 235), (1600, 1200)] {
            let img = RgbImage::new(w, h);
            let (fitted, resolution) = fit_qwen(&img);
            let area = u64::from(resolution) * u64::from(resolution);
            let ratio = f64::from(fitted.width()) / f64::from(fitted.height());
            let rw = (((area as f64 * ratio).sqrt() / f64::from(QWEN_MULTIPLE)).round_ties_even()
                as u32)
                * QWEN_MULTIPLE;
            let rh = (((area as f64 / ratio).sqrt() / f64::from(QWEN_MULTIPLE)).round_ties_even()
                as u32)
                * QWEN_MULTIPLE;
            assert!(
                rw >= QWEN_MULTIPLE && rh >= QWEN_MULTIPLE,
                "qwen snapped {w}x{h} to {rw}x{rh}"
            );
        }
    }
}

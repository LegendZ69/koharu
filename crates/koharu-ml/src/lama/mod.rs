//! LaMa inpainting, run as IOPaint runs it: Big-LaMa's FFC ResNet generator,
//! fine-tuned on manga, given the masked regions of a page.
//!
//! Upstream:
//! https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7
//! https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/model/base.py

mod config;
mod model;
mod processor;

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, GrayImage, RgbImage};
use koharu_runtime::{Library, Repository, Turn};
use koharu_torch::{Device, Kind, Tensor};

use self::{config::FFCResNetGeneratorConfig, model::Model};

const REPOSITORY: Repository = Repository::model(
    "mayocream/lama-manga",
    "f91c85b26913b3e83f9877867b4c336da3675238",
);

/// The longest side LaMa redraws whole; a larger image goes a crop around
/// each masked region at a time, as IOPaint's `InpaintModel` does.
pub const WHOLE: u32 = 800;

#[derive(Debug)]
pub struct Lama {
    device: Device,
    model: Model,
}

impl Lama {
    pub async fn load(device: &crate::Device) -> Result<Self> {
        let (device, kind) = crate::torch::device(device);
        let [weights] = REPOSITORY
            .resolve(["lama-manga.safetensors"])
            .await
            .context("failed to resolve LaMa's files")?;

        let _turn = Turn::take(Library::Torch);
        let mut model = Model::new(&FFCResNetGeneratorConfig::default(), device, kind)?;
        model.load(&weights)?;
        Ok(Self { device, model })
    }

    /// `image` repainted where `mask` is white, IOPaint's
    /// `InpaintModel.__call__` at its defaults: a page over 800 pixels on its
    /// long side goes a crop at a time, with a margin of 128 around each masked
    /// region.
    /// https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/schema.py#L206-L214
    pub fn inference(&self, image: &DynamicImage, mask: &GrayImage) -> Result<RgbImage> {
        let image = image.to_rgb8();
        ensure!(
            image.dimensions() == mask.dimensions(),
            "image and mask dimensions differ: image={:?}, mask={:?}",
            image.dimensions(),
            mask.dimensions()
        );
        ensure!(
            image.width() > 0 && image.height() > 0,
            "image dimensions must be non-zero"
        );
        crate::torch::inference(|| {
            if image.width().max(image.height()) <= WHOLE {
                return self.pad_forward(&image, mask);
            }

            let boxes = processor::boxes_from_mask(mask);
            let mut crop_results = Vec::with_capacity(boxes.len());
            for bounding_box in boxes {
                let crop_box =
                    processor::crop_box(image.width(), image.height(), bounding_box, 128);
                let [left, top, right, bottom] = crop_box;
                let crop_image =
                    image::imageops::crop_imm(&image, left, top, right - left, bottom - top)
                        .to_image();
                let crop_mask =
                    image::imageops::crop_imm(mask, left, top, right - left, bottom - top)
                        .to_image();
                crop_results.push((self.pad_forward(&crop_image, &crop_mask)?, crop_box));
            }

            let mut result = image;
            for (crop_result, [left, top, _, _]) in crop_results {
                image::imageops::replace(&mut result, &crop_result, left.into(), top.into());
            }
            Ok(result)
        })
    }

    /// IOPaint's `_pad_forward`: the image and mask padded, through the network,
    /// cropped back, and blended over the image by the mask, its default
    /// `sd_keep_unmasked_area`.
    fn pad_forward(&self, image: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        let width = image.width();
        let height = image.height();
        if self.device == Device::Mps {
            // libtorch's MPS backend compiles and permanently caches an
            // MPSGraphExecutable for every operator at every distinct input
            // shape (koharu-rs/koharu#1295). Keeping both padding and alpha
            // blending on the host guarantees that every tensor touching MPS
            // has dimensions quantized to multiples of 128 (at most 49 shapes
            // within `WHOLE`), preventing unbounded graph & wired Metal growth.
            let (model_image, model_mask, out_width, out_height) =
                processor::prepare_mps_inputs(image, mask, 128)?;
            let output = self
                .model
                .forward(&model_image, &model_mask)?
                .clamp(
                    Some(koharu_torch::Scalar::from(0.0)),
                    Some(koharu_torch::Scalar::from(1.0)),
                )?
                .mul_scalar(255.0)?
                .to_kind(Kind::Uint8)?
                .to(Device::Cpu)?
                .view([-1])?;
            let predicted = Vec::<u8>::try_from(&output)?;
            return processor::blend_mps_output(&predicted, out_width, out_height, image, mask);
        }
        let image_tensor = Tensor::from_slice(image.as_raw())?
            .view([i64::from(height), i64::from(width), 3])?
            .to(self.device)?
            .permute([2, 0, 1])?
            .unsqueeze(0)?
            .contiguous(koharu_torch::MemoryFormat::Contiguous)?;
        let mask_tensor = Tensor::from_slice(mask.as_raw())?
            .view([i64::from(height), i64::from(width)])?
            .to(self.device)?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .contiguous(koharu_torch::MemoryFormat::Contiguous)?;
        let model_image =
            processor::pad_img_to_modulo(image_tensor.to_kind(Kind::Float)?.div_scalar(255.0)?, 8)?;
        let model_mask =
            processor::pad_img_to_modulo(mask_tensor.gt_scalar(0.0)?.to_kind(Kind::Float)?, 8)?;
        let output = (self
            .model
            .forward(&model_image, &model_mask)?
            .narrow(2, 0, i64::from(height))?
            .narrow(3, 0, i64::from(width))?
            .clamp(
                Some(koharu_torch::Scalar::from(0.0)),
                Some(koharu_torch::Scalar::from(1.0)),
            )?)
        .mul_scalar(255.0)?;
        let output = output.to_kind(Kind::Uint8)?;
        let alpha = mask_tensor.to_kind(Kind::Float)?.div_scalar(255.0)?;
        let output = (output.to_kind(Kind::Float)?.mul_tensor(&alpha)?)
            .add_tensor(
                &image_tensor
                    .to_kind(Kind::Float)?
                    .mul_tensor(&alpha.ones_like(None, None)?.sub_tensor(&alpha, 1)?)?,
                1,
            )?
            .to_kind(Kind::Uint8)?;
        processor::post_process(&output, width, height)
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};

    use super::Lama;

    #[tokio::test]
    #[ignore = "downloads the checkpoint and requires the LibTorch runtime"]
    async fn mps_inference_preserves_unmasked_pixels_across_varied_sizes() -> Result<()> {
        let device = koharu_runtime::device().await?;
        let model = Lama::load(device).await?;
        for (width, height) in [(241u32, 351u32), (302, 398), (490, 356)] {
            let mut img = RgbImage::new(width, height);
            for (x, y, px) in img.enumerate_pixels_mut() {
                *px = Rgb([
                    ((x * 7 + y) % 256) as u8,
                    ((y * 5) % 256) as u8,
                    ((x + y * 3) % 256) as u8,
                ]);
            }
            let mut mask = GrayImage::new(width, height);
            for y in 40..80 {
                for x in 40..80 {
                    mask.put_pixel(x, y, Luma([255]));
                }
            }
            let out = model.inference(&DynamicImage::ImageRgb8(img.clone()), &mask)?;
            assert_eq!(out.dimensions(), (width, height));
            assert_eq!(out.get_pixel(0, 0), img.get_pixel(0, 0));
            assert_eq!(
                out.get_pixel(width - 1, height - 1),
                img.get_pixel(width - 1, height - 1)
            );
        }
        Ok(())
    }
}

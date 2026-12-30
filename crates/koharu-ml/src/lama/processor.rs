//! IOPaint's LaMa preprocessing and postprocessing: crop boxes around the
//! mask, symmetric padding to a multiple of 8, and the tensor back to pixels.
//!
//! Original implementations:
//! https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/model/base.py#L57-L192
//! https://github.com/Sanster/IOPaint/blob/61a759fb3f332bacdce8b2813f4837495c9b86e0/iopaint/helper.py#L187-L267

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage};
use imageproc::contours::{BorderType, find_contours_with_threshold};
use koharu_torch::{Device, Kind, Tensor};

pub(super) fn boxes_from_mask(mask: &GrayImage) -> Vec<[u32; 4]> {
    let width = mask.width();
    let mut left = width;
    let mut top = mask.height();
    let mut right = 0;
    let mut bottom = 0;
    for y in 0..mask.height() {
        let row = &mask.as_raw()[y as usize * width as usize..(y + 1) as usize * width as usize];
        let Some(row_left) = row.iter().position(|value| *value > 127) else {
            continue;
        };
        let row_right = row
            .iter()
            .rposition(|value| *value > 127)
            .expect("masked row must have a right edge");
        left = left.min(row_left as u32);
        top = top.min(y);
        right = right.max(row_right as u32 + 1);
        bottom = y + 1;
    }
    if right <= left || bottom <= top {
        return Vec::new();
    }

    let cropped_width = right - left;
    let cropped_height = bottom - top;
    let padded_width = cropped_width + 2;
    let mut padded = GrayImage::new(padded_width, cropped_height + 2);
    for y in 0..cropped_height as usize {
        let source_start = (top as usize + y) * width as usize + left as usize;
        let target_start = (y + 1) * padded_width as usize + 1;
        padded.as_flat_samples_mut().samples[target_start..target_start + cropped_width as usize]
            .copy_from_slice(&mask.as_raw()[source_start..source_start + cropped_width as usize]);
    }

    find_contours_with_threshold::<u32>(&padded, 127)
        .into_iter()
        .filter(|contour| contour.border_type == BorderType::Outer && contour.parent.is_none())
        .filter_map(|contour| {
            let mut points = contour.points.into_iter();
            let first = points.next()?;
            let mut contour_left = first.x;
            let mut contour_top = first.y;
            let mut contour_right = first.x;
            let mut contour_bottom = first.y;
            for point in points {
                contour_left = contour_left.min(point.x);
                contour_top = contour_top.min(point.y);
                contour_right = contour_right.max(point.x);
                contour_bottom = contour_bottom.max(point.y);
            }
            Some([
                left + contour_left.saturating_sub(1),
                top + contour_top.saturating_sub(1),
                (left + contour_right).min(mask.width()),
                (top + contour_bottom).min(mask.height()),
            ])
        })
        .filter(|[left, top, right, bottom]| right > left && bottom > top)
        .collect()
}

pub(super) fn crop_box(
    image_width: u32,
    image_height: u32,
    [left, top, right, bottom]: [u32; 4],
    margin: u32,
) -> [u32; 4] {
    let image_width = i64::from(image_width);
    let image_height = i64::from(image_height);
    let crop_width = i64::from(right - left) + i64::from(margin) * 2;
    let crop_height = i64::from(bottom - top) + i64::from(margin) * 2;
    let center_x = (i64::from(left) + i64::from(right)) / 2;
    let center_y = (i64::from(top) + i64::from(bottom)) / 2;

    let raw_left = center_x - crop_width / 2;
    let raw_right = center_x + crop_width / 2;
    let raw_top = center_y - crop_height / 2;
    let raw_bottom = center_y + crop_height / 2;

    let mut left = raw_left.max(0);
    let mut right = raw_right.min(image_width);
    let mut top = raw_top.max(0);
    let mut bottom = raw_bottom.min(image_height);

    if raw_left < 0 {
        right += -raw_left;
    }
    if raw_right > image_width {
        left -= raw_right - image_width;
    }
    if raw_top < 0 {
        bottom += -raw_top;
    }
    if raw_bottom > image_height {
        top -= raw_bottom - image_height;
    }

    [
        left.clamp(0, image_width) as u32,
        top.clamp(0, image_height) as u32,
        right.clamp(0, image_width) as u32,
        bottom.clamp(0, image_height) as u32,
    ]
}

pub(super) fn post_process(tensor: &Tensor, width: u32, height: u32) -> Result<RgbImage> {
    let tensor = tensor
        .squeeze_dim(0)?
        .permute([1, 2, 0])?
        .contiguous(koharu_torch::MemoryFormat::Contiguous)?
        .to(Device::Cpu)?
        .view([-1])?;
    let rgb = Vec::<u8>::try_from(&tensor)?;
    RgbImage::from_raw(width, height, rgb).context("failed to convert LaMa tensor to RGB image")
}

pub(super) fn pad_img_to_modulo(tensor: Tensor, modulo: u32) -> Result<Tensor> {
    let height = tensor.size()[2] as u32;
    let width = tensor.size()[3] as u32;
    let out_height = ceil_modulo(height, modulo);
    let out_width = ceil_modulo(width, modulo);
    let height_indices = symmetric_indices(height, out_height, tensor.device())?;
    let width_indices = symmetric_indices(width, out_width, tensor.device())?;
    Ok(tensor
        .index_select(2, &height_indices)?
        .index_select(3, &width_indices)?)
}

/// Builds symmetrically padded `[1, 3, out_height, out_width]` image and
/// `[1, 1, out_height, out_width]` binary mask tensors on CPU before a single
/// transfer to MPS so no arbitrary-shape tensor ever triggers an MPS graph.
pub(super) fn prepare_mps_inputs(
    image: &RgbImage,
    mask: &GrayImage,
    modulo: u32,
) -> Result<(Tensor, Tensor, u32, u32)> {
    let (width, height) = image.dimensions();
    let out_width = ceil_modulo(width, modulo);
    let out_height = ceil_modulo(height, modulo);
    let src_x: Vec<usize> = (0..out_width)
        .map(|x| crate::image::symmetric_index(x, width) as usize)
        .collect();
    let src_y: Vec<usize> = (0..out_height)
        .map(|y| crate::image::symmetric_index(y, height) as usize)
        .collect();

    let (w, ow, oh) = (width as usize, out_width as usize, out_height as usize);
    let plane = ow * oh;
    let mut img_chw = vec![0.0f32; 3 * plane];
    let mut mask_hw = vec![0.0f32; plane];
    let img_raw = image.as_raw();
    let mask_raw = mask.as_raw();

    for (dy, &sy) in src_y.iter().enumerate() {
        let dst_row = dy * ow;
        let src_row_img = sy * w * 3;
        let src_row_mask = sy * w;
        for (dx, &sx) in src_x.iter().enumerate() {
            let dst = dst_row + dx;
            let p = src_row_img + sx * 3;
            img_chw[dst] = f32::from(img_raw[p]) / 255.0;
            img_chw[plane + dst] = f32::from(img_raw[p + 1]) / 255.0;
            img_chw[2 * plane + dst] = f32::from(img_raw[p + 2]) / 255.0;
            mask_hw[dst] = if mask_raw[src_row_mask + sx] > 0 {
                1.0
            } else {
                0.0
            };
        }
    }

    let model_image = Tensor::from_slice(&img_chw)?
        .view([1, 3, i64::from(out_height), i64::from(out_width)])?
        .to(Device::Mps)?;
    let model_mask = Tensor::from_slice(&mask_hw)?
        .view([1, 1, i64::from(out_height), i64::from(out_width)])?
        .to(Device::Mps)?;
    Ok((model_image, model_mask, out_width, out_height))
}

/// Crops `[1, 3, out_height, out_width]` CHW `u8` predictions back to
/// `image`'s dimensions and alpha-blends them with `image` by `mask` on CPU,
/// matching the tensor postprocessing arithmetic without MPS shape graphs.
pub(super) fn blend_mps_output(
    predicted_chw: &[u8],
    out_width: u32,
    out_height: u32,
    image: &RgbImage,
    mask: &GrayImage,
) -> Result<RgbImage> {
    let (width, height) = image.dimensions();
    let (w, h, ow, oh) = (
        width as usize,
        height as usize,
        out_width as usize,
        out_height as usize,
    );
    let plane = ow * oh;
    anyhow::ensure!(
        predicted_chw.len() == 3 * plane,
        "unexpected LaMa output length {} for 3x{}x{}",
        predicted_chw.len(),
        oh,
        ow
    );
    let img_raw = image.as_raw();
    let mask_raw = mask.as_raw();
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let pred_row = y * ow;
        let orig_row = y * w;
        for x in 0..w {
            let alpha = f32::from(mask_raw[orig_row + x]) / 255.0;
            let inv_alpha = 1.0 - alpha;
            let pred_idx = pred_row + x;
            let dst = (orig_row + x) * 3;
            for c in 0..3 {
                let pred = f32::from(predicted_chw[c * plane + pred_idx]);
                let orig = f32::from(img_raw[dst + c]);
                rgb[dst + c] = (pred * alpha + orig * inv_alpha).clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage::from_raw(width, height, rgb).context("failed to convert LaMa output to RGB image")
}

fn ceil_modulo(value: u32, modulo: u32) -> u32 {
    if value.is_multiple_of(modulo) {
        value
    } else {
        (value / modulo + 1) * modulo
    }
}

fn symmetric_indices(length: u32, output_length: u32, device: Device) -> Result<Tensor> {
    if !device.is_cuda() {
        let indices = (0..output_length)
            .map(|index| i64::from(crate::image::symmetric_index(index, length)))
            .collect::<Vec<_>>();
        return Ok(Tensor::from_slice(&indices)?.to(device)?);
    }
    let length = i64::from(length);
    let period = length * 2;
    let indices = Tensor::arange(i64::from(output_length), (Kind::Int64, device))?;
    let indices =
        indices.sub_tensor(&indices.floor_divide_scalar(period)?.mul_scalar(period)?, 1)?;
    Ok(indices.where_self(
        &indices.lt_scalar(length)?,
        &indices.sub_scalar(period, 1)?.neg()?.sub_scalar(1, 1)?,
    )?)
}

#[cfg(test)]
mod tests {
    use image::{Luma, Rgb};

    use super::*;

    #[test]
    fn blend_mps_output_crops_padded_canvas_and_blends_by_mask() -> Result<()> {
        let mut image = RgbImage::new(3, 2);
        let mut mask = GrayImage::new(3, 2);
        for y in 0..2 {
            for x in 0..3 {
                image.put_pixel(x, y, Rgb([10, 20, 30]));
            }
        }
        mask.put_pixel(0, 0, Luma([0]));
        mask.put_pixel(1, 0, Luma([255]));
        mask.put_pixel(2, 0, Luma([128]));

        // Padded 4x4 CHW buffer filled with [210, 120, 60] inside the image region.
        let (ow, oh) = (4u32, 4u32);
        let plane = (ow * oh) as usize;
        let mut pred = vec![0u8; 3 * plane];
        for i in 0..plane {
            pred[i] = 210;
            pred[plane + i] = 120;
            pred[2 * plane + i] = 60;
        }
        let out = blend_mps_output(&pred, ow, oh, &image, &mask)?;
        assert_eq!(out.dimensions(), (3, 2));
        // Unmasked pixel keeps original verbatim.
        assert_eq!(*out.get_pixel(0, 0), Rgb([10, 20, 30]));
        // Fully masked pixel takes predicted verbatim.
        assert_eq!(*out.get_pixel(1, 0), Rgb([210, 120, 60]));
        // Partially masked pixel matches alpha * pred + (1 - alpha) * orig.
        let alpha = 128.0f32 / 255.0;
        let expected = Rgb([
            (210.0 * alpha + 10.0 * (1.0 - alpha)) as u8,
            (120.0 * alpha + 20.0 * (1.0 - alpha)) as u8,
            (60.0 * alpha + 30.0 * (1.0 - alpha)) as u8,
        ]);
        assert_eq!(*out.get_pixel(2, 0), expected);
        Ok(())
    }
}

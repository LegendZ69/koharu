//! RF-DETR image preprocessing and instance segmentation postprocessing.
//!
//! https://github.com/roboflow/rf-detr/blob/4ab7c18729de9d02ffd0495795d0831b5630f01b/src/rfdetr/detr.py
//! https://github.com/roboflow/rf-detr/blob/4ab7c18729de9d02ffd0495795d0831b5630f01b/src/rfdetr/models/postprocess.py
//!
//! The checkpoint was trained on letterboxed pages instead of RF-DETR's
//! square resize: albumentations 2.0.8's `LongestMaxSize(resolution,
//! area_for_downscale="image")`, then `PadIfNeeded` to a square with the page
//! top-left on white (255), then RF-DETR's `Normalize`. Predictions map back
//! by one scale to a square of the page's long side, cropped to the page.

use anyhow::{Result, ensure};
use image::DynamicImage;
use koharu_torch::{Device, IndexOp, Kind, Tensor};

use super::{
    config::{Config, Thresholds},
    model::Output,
};

/// Text's label, first in the checkpoint's classes as in
/// `Thresholds::with_background`.
const TEXT: i64 = 0;

#[derive(Debug, Clone)]
pub(super) struct ImageProcessor {
    resolution: i64,
    num_select: i64,
    class_names: Vec<String>,
}

impl ImageProcessor {
    pub(super) fn new(config: &Config) -> Result<Self> {
        ensure!(config.resolution > 0, "RF-DETR resolution must be positive");
        ensure!(
            config.resolution % 24 == 0,
            "RF-DETR resolution must be divisible by patch_size * num_windows"
        );
        ensure!(config.num_select > 0, "RF-DETR num_select must be positive");
        Ok(Self {
            resolution: config.resolution,
            num_select: config.num_select,
            class_names: config.class_names(),
        })
    }

    pub(super) fn preprocess(&self, image: &DynamicImage, device: Device) -> Result<Tensor> {
        ensure!(
            image.width() > 0 && image.height() > 0,
            "cannot segment an empty image"
        );
        let image = image.to_rgb8();
        let (height, width) = (i64::from(image.height()), i64::from(image.width()));
        if device == Device::Mps {
            // Keep variable-size resize/letterbox on CPU so MPS only ever sees
            // one fixed `[1, 3, resolution, resolution]` input shape instead of
            // compiling and caching new MPSGraphExecutables per page size.
            let canvas = preprocess_cpu(&image, self.resolution as usize);
            return Ok(Tensor::from_slice(&canvas)?
                .view([1, 3, self.resolution, self.resolution])?
                .to(device)?);
        }
        let pixels = Tensor::from_slice(image.as_raw())?
            .view([height, width, 3])?
            .permute([2, 0, 1])?
            .to(device)?
            .to_kind(Kind::Float)?;
        // LongestMaxSize scales both sides by one factor and rounds them as
        // Python's round() does.
        let scale = self.resolution as f64 / height.max(width) as f64;
        let side = |length: i64| ((length as f64 * scale).round_ties_even() as i64).max(1);
        let (resized_height, resized_width) = (side(height), side(width));
        let resized = if (resized_height, resized_width) == (height, width) {
            pixels
        } else if scale < 1.0 {
            // cv2.INTER_AREA, which is separable.
            let rows = area_weights(height, resized_height, device)?;
            let columns = area_weights(width, resized_width, device)?;
            rows.matmul(&pixels)?
                .matmul(&columns.transpose_int(0, 1)?)?
        } else {
            // cv2.INTER_LINEAR. OpenCV weighs 8-bit pixels in 11-bit fixed
            // point, so a pixel can differ from training's by one level.
            pixels
                .unsqueeze(0)?
                .upsample_bilinear2d([resized_height, resized_width], false, None, None)?
                .squeeze_dim(0)?
        };
        // cv2.resize returns 8-bit pixels. Ties round to even here, but
        // OpenCV's path for shrinking by exactly 2 rounds them up, so a pixel
        // there can also differ by one level.
        let resized = resized.round()?;

        let canvas = Tensor::full(
            [3, self.resolution, self.resolution],
            255.0,
            (Kind::Float, device),
        )?;
        canvas
            .narrow(1, 0, resized_height)?
            .narrow(2, 0, resized_width)?
            .copy_(&resized, false)?;
        let mean = Tensor::from_slice(&[0.485f32, 0.456, 0.406])?
            .view([3, 1, 1])?
            .to(device)?;
        let std = Tensor::from_slice(&[0.229f32, 0.224, 0.225])?
            .view([3, 1, 1])?
            .to(device)?;
        Ok(canvas
            .div_scalar(255.0)?
            .sub_tensor(&mean, 1)?
            .div_tensor(&std)?
            .unsqueeze(0)?)
    }

    pub(super) fn postprocess(
        &self,
        output: &Output,
        image_width: u32,
        image_height: u32,
        thresholds: Thresholds,
    ) -> Result<Vec<Detection>> {
        validate_thresholds(thresholds)?;
        let logits_size = output.pred_logits.size();
        ensure!(
            logits_size == [1, 300, 5],
            "unexpected RF-DETR logits shape {logits_size:?}"
        );
        ensure!(
            output.pred_boxes.size() == [1, 300, 4],
            "unexpected RF-DETR box shape {:?}",
            output.pred_boxes.size()
        );
        let mask_size = self.resolution / 4;
        ensure!(
            output.pred_masks.size() == [1, 300, mask_size, mask_size],
            "unexpected RF-DETR mask shape {:?}",
            output.pred_masks.size()
        );
        // The letterboxed input covers a square of the page's long side.
        let square = image_width.max(image_height);

        let is_mps = output.pred_logits.device() == Device::Mps;
        let pred_logits = if is_mps {
            output.pred_logits.to(Device::Cpu)?
        } else {
            output.pred_logits.alias()?
        };
        let pred_boxes = if is_mps {
            output.pred_boxes.to(Device::Cpu)?
        } else {
            output.pred_boxes.alias()?
        };

        // PostProcess ranks every query/class pair, including the checkpoint's
        // fifth background logit slot, before applying the caller threshold.
        let (scores, indexes) =
            pred_logits
                .sigmoid()?
                .view([1, -1])?
                .topk(self.num_select, 1, true, true)?;
        let scores = scores.i(0)?;
        let indexes = indexes.i(0)?;
        let query_indexes = indexes.floor_divide_scalar(5)?;
        let labels = indexes.remainder_scalar(5)?;
        let thresholds = Tensor::from_slice(&thresholds.with_background())?
            .to(scores.device())?
            .index_select(0, &labels)?;
        let keep = scores.gt_tensor(&thresholds)?;
        let selected = keep.nonzero()?.view([-1])?;

        if selected.size()[0] == 0 {
            return Ok(Vec::new());
        }

        let scores = scores.index_select(0, &selected)?;
        let labels = labels.index_select(0, &selected)?;
        let query_indexes = query_indexes.index_select(0, &selected)?;
        let boxes = pred_boxes.i(0)?.index_select(0, &query_indexes)?;
        let center = boxes.i((.., 0..2))?;
        let half_size = (boxes.i((.., 2..4))?).div_scalar(2.0)?;
        let boxes = (Tensor::cat(
            &[
                center.sub_tensor(&half_size, 1)?,
                center.add_tensor(&half_size, 1)?,
            ],
            1,
        )?)
        .mul_scalar(f64::from(square))?;

        let floats = Tensor::cat(&[scores.unsqueeze(1)?, boxes], 1)?;
        let floats = Vec::<f32>::try_from(floats.reshape([-1])?)?;
        let labels = Vec::<i64>::try_from(labels.reshape([-1])?)?;
        let queries = Vec::<i64>::try_from(query_indexes.reshape([-1])?)?;

        let kept = one_label_per_query(&queries, &labels);
        let mut detections = Vec::with_capacity(kept.len());

        if is_mps {
            // Projecting each detection mask on MPS compiles new
            // MPSGraphExecutables per page size and per detection bounding box
            // and forces two synchronous GPU readbacks per object. Reading only
            // the contiguous `[mask_size, mask_size]` slice for each kept query
            // keeps MPS strictly shape-static and eliminates GPU stalls.
            let masks_root = output.pred_masks.i(0)?;
            for index in kept {
                let label = labels[index];
                let native = masks_root
                    .select_int(0, queries[index])?
                    .to(Device::Cpu)?
                    .to_kind(Kind::Float)?
                    .reshape([-1])?;
                let native = Vec::<f32>::try_from(native)?;
                let mask = project_mask_cpu(
                    &native,
                    mask_size as usize,
                    square,
                    image_width,
                    image_height,
                );
                detections.push(Detection {
                    label: self
                        .class_names
                        .get(label as usize)
                        .cloned()
                        .unwrap_or_else(|| "__background__".to_owned()),
                    score: floats[index * 5],
                    bbox: floats[index * 5 + 1..index * 5 + 5].try_into().unwrap(),
                    mask,
                });
            }
            return Ok(detections);
        }

        // Gathering before interpolation is output-equivalent to upstream and
        // avoids allocating resized masks for candidates rejected by threshold.
        let masks = output.pred_masks.i(0)?.index_select(0, &query_indexes)?;

        for index in kept {
            let label = labels[index];
            // RF-DETR defines masks by bilinearly projecting each native mask to
            // the square the input covers and thresholding at zero; the page is
            // its top-left. Resolve one mask at a time to preserve that exact
            // contract without retaining an N-by-page tensor, then keep only
            // its non-zero page-space extent.
            let mask = masks
                .i(index as i64)?
                .unsqueeze(0)?
                .unsqueeze(0)?
                .upsample_bilinear2d([i64::from(square), i64::from(square)], false, None, None)?
                .narrow(2, 0, i64::from(image_height))?
                .narrow(3, 0, i64::from(image_width))?
                .gt_scalar(0.0)?
                .to_kind(Kind::Uint8)?;
            let rows = mask
                .count_nonzero_dim_intlist(&[0i64, 1, 3][..])?
                .gt_scalar(0)?
                .to_kind(Kind::Int64)?;
            let columns = mask
                .count_nonzero_dim_intlist(&[0i64, 1, 2][..])?
                .gt_scalar(0)?
                .to_kind(Kind::Int64)?;
            let occupied = Tensor::stack(
                &[
                    mask.count_nonzero(None)?,
                    columns.argmax(None, false)?,
                    rows.argmax(None, false)?,
                    columns
                        .flip([0])?
                        .argmax(None, false)?
                        .sub_scalar(i64::from(image_width), 1)?
                        .neg()?,
                    rows.flip([0])?
                        .argmax(None, false)?
                        .sub_scalar(i64::from(image_height), 1)?
                        .neg()?,
                ],
                0,
            )?;
            let occupied = Vec::<i64>::try_from(occupied.reshape([-1])?)?;
            let area = occupied[0].clamp(0, i64::from(u32::MAX)) as u32;
            let (x, y, right, bottom) = if area == 0 {
                (0, 0, 0, 0)
            } else {
                (
                    occupied[1] as u32,
                    occupied[2] as u32,
                    occupied[3] as u32,
                    occupied[4] as u32,
                )
            };
            let width = right.saturating_sub(x);
            let height = bottom.saturating_sub(y);
            let pixels = if width == 0 || height == 0 {
                Vec::new()
            } else {
                Vec::<u8>::try_from(
                    (mask.i((
                        0,
                        0,
                        i64::from(y)..i64::from(bottom),
                        i64::from(x)..i64::from(right),
                    ))?)
                    .mul_scalar(255)?
                    .reshape([-1])?,
                )?
            };
            detections.push(Detection {
                label: self
                    .class_names
                    .get(label as usize)
                    .cloned()
                    .unwrap_or_else(|| "__background__".to_owned()),
                score: floats[index * 5],
                bbox: floats[index * 5 + 1..index * 5 + 5].try_into().unwrap(),
                mask: Mask {
                    x,
                    y,
                    width,
                    height,
                    pixels,
                },
            });
        }

        Ok(detections)
    }
}

/// The selections to keep, in their order: one per query, its text if it
/// has one, or else its best-scoring class, which the selections, sorted by
/// score, list first.
///
/// RF-DETR keeps every class a query scores above its threshold, so one box
/// can come back as both text and onomatopoeia (roboflow/rf-detr#1414). This
/// checkpoint's classes are exclusive: in its training labels, text and
/// onomatopoeia overlap by an IoU of 0.5 only 10 times in 172,836 boxes. On
/// 212 pages of Blue Archive's comics, 77 boxes came back as both, and text
/// was right for 42 of the 56 that could be told apart: the onomatopoeia
/// class also scores asides and balloon lettering, while the higher score
/// was right for 29.
fn one_label_per_query(queries: &[i64], labels: &[i64]) -> Vec<usize> {
    let mut chosen = std::collections::HashMap::new();
    for (index, (&query, &label)) in queries.iter().zip(labels).enumerate() {
        chosen
            .entry(query)
            .and_modify(|kept| {
                if label == TEXT {
                    *kept = index;
                }
            })
            .or_insert(index);
    }
    let mut kept: Vec<usize> = chosen.into_values().collect();
    kept.sort_unstable();
    kept
}

/// cv2.resize's INTER_AREA weights for shrinking an axis of `input` pixels to
/// `output`, as an `output` × `input` matrix. Follows `computeResizeAreaTab`
/// in OpenCV's imgproc/src/resize.cpp, including its 1e-3 cut-offs.
fn area_weights(input: i64, output: i64, device: Device) -> Result<Tensor> {
    let scale = 1.0 / (output as f64 / input as f64);
    let mut weights = vec![0.0f32; (output * input) as usize];
    for (dst, row) in weights.chunks_exact_mut(input as usize).enumerate() {
        let start = dst as f64 * scale;
        let end = start + scale;
        let cell = scale.min(input as f64 - start);
        let last = (end.floor() as i64).min(input - 1);
        let first = (start.ceil() as i64).min(last);
        if first as f64 - start > 1e-3 {
            row[first as usize - 1] += ((first as f64 - start) / cell) as f32;
        }
        for src in first..last {
            row[src as usize] += (1.0 / cell) as f32;
        }
        if end - last as f64 > 1e-3 {
            row[last as usize] += ((end - last as f64).min(1.0).min(cell) / cell) as f32;
        }
    }
    Ok(Tensor::from_slice(&weights)?
        .view([output, input])?
        .to(device)?)
}

/// Sparse representation of `area_weights` (2–4 taps per output pixel) for
/// host-side separable `INTER_AREA` resizing on MPS.
fn area_taps(input: usize, output: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = 1.0 / (output as f64 / input as f64);
    let mut rows = Vec::with_capacity(output);
    for dst in 0..output {
        let start = dst as f64 * scale;
        let end = start + scale;
        let cell = scale.min(input as f64 - start);
        let last = (end.floor() as usize).min(input - 1);
        let first = (start.ceil() as usize).min(last);
        let mut taps = Vec::with_capacity(last.saturating_sub(first) + 3);
        if first as f64 - start > 1e-3 && first > 0 {
            taps.push((first - 1, ((first as f64 - start) / cell) as f32));
        }
        for src in first..last {
            taps.push((src, (1.0 / cell) as f32));
        }
        if end - last as f64 > 1e-3 {
            let weight = ((end - last as f64).min(1.0).min(cell) / cell) as f32;
            if let Some(existing) = taps.iter_mut().find(|(idx, _)| *idx == last) {
                existing.1 += weight;
            } else {
                taps.push((last, weight));
            }
        }
        rows.push(taps);
    }
    rows
}

/// 1D bilinear interpolation taps matching PyTorch's
/// `upsample_bilinear2d(..., align_corners=false)`.
fn bilinear_taps(input: usize, output: usize) -> Vec<(usize, usize, f32, f32)> {
    let scale = input as f64 / output as f64;
    let last = input.saturating_sub(1);
    (0..output)
        .map(|dst| {
            let coord = ((dst as f64 + 0.5) * scale - 0.5).max(0.0);
            let i0 = (coord.floor() as usize).min(last);
            let i1 = (i0 + 1).min(last);
            let w1 = if i0 == i1 {
                0.0
            } else {
                (coord - i0 as f64).clamp(0.0, 1.0) as f32
            };
            (i0, i1, 1.0 - w1, w1)
        })
        .collect()
}

/// Host-side equivalent of `ImageProcessor::preprocess` returning normalized
/// `[3, resolution, resolution]` CHW `f32` pixels.
fn preprocess_cpu(image: &image::RgbImage, resolution: usize) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let (width, height) = (image.width() as usize, image.height() as usize);
    let scale = resolution as f64 / height.max(width) as f64;
    let side = |length: usize| ((length as f64 * scale).round_ties_even() as usize).max(1);
    let (resized_height, resized_width) = (side(height), side(width));

    let plane = resolution * resolution;
    let mut canvas = vec![0.0f32; 3 * plane];
    for c in 0..3 {
        let white = (1.0 - MEAN[c]) / STD[c];
        canvas[c * plane..(c + 1) * plane].fill(white);
    }

    let raw = image.as_raw();
    if (resized_height, resized_width) == (height, width) {
        for y in 0..height {
            let src_row = y * width * 3;
            let dst_row = y * resolution;
            for x in 0..width {
                let p = src_row + x * 3;
                for c in 0..3 {
                    canvas[c * plane + dst_row + x] =
                        (f32::from(raw[p + c]) / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
        return canvas;
    }

    let mut row_buf = vec![0.0f32; 3 * width];
    if scale < 1.0 {
        let row_taps = area_taps(height, resized_height);
        let col_taps = area_taps(width, resized_width);
        for (dst_y, y_taps) in row_taps.iter().enumerate() {
            row_buf.fill(0.0);
            for &(src_y, wy) in y_taps {
                let src_row = src_y * width * 3;
                for x in 0..width {
                    let p = src_row + x * 3;
                    row_buf[x] += wy * f32::from(raw[p]);
                    row_buf[width + x] += wy * f32::from(raw[p + 1]);
                    row_buf[2 * width + x] += wy * f32::from(raw[p + 2]);
                }
            }
            let dst_row = dst_y * resolution;
            for (dst_x, x_taps) in col_taps.iter().enumerate() {
                for c in 0..3 {
                    let band = &row_buf[c * width..(c + 1) * width];
                    let mut acc = 0.0f32;
                    for &(src_x, wx) in x_taps {
                        acc += wx * band[src_x];
                    }
                    let rounded = acc.round_ties_even();
                    canvas[c * plane + dst_row + dst_x] = (rounded / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
    } else {
        let row_taps = bilinear_taps(height, resized_height);
        let col_taps = bilinear_taps(width, resized_width);
        for (dst_y, &(y0, y1, wy0, wy1)) in row_taps.iter().enumerate() {
            let r0 = y0 * width * 3;
            let r1 = y1 * width * 3;
            for x in 0..width {
                let p0 = r0 + x * 3;
                let p1 = r1 + x * 3;
                row_buf[x] = wy0 * f32::from(raw[p0]) + wy1 * f32::from(raw[p1]);
                row_buf[width + x] = wy0 * f32::from(raw[p0 + 1]) + wy1 * f32::from(raw[p1 + 1]);
                row_buf[2 * width + x] =
                    wy0 * f32::from(raw[p0 + 2]) + wy1 * f32::from(raw[p1 + 2]);
            }
            let dst_row = dst_y * resolution;
            for (dst_x, &(x0, x1, wx0, wx1)) in col_taps.iter().enumerate() {
                for c in 0..3 {
                    let band = &row_buf[c * width..(c + 1) * width];
                    let acc = wx0 * band[x0] + wx1 * band[x1];
                    let rounded = acc.round_ties_even();
                    canvas[c * plane + dst_row + dst_x] = (rounded / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
    }

    canvas
}

/// Bilinearly projects one native `[mask_size, mask_size]` mask onto the
/// `[image_height, image_width]` top-left region of a `[square, square]`
/// letterboxed page, thresholding at `> 0.0` and keeping its tight bounding
/// box. Restricting evaluation to the native mask's positive support avoids
/// touching empty background pixels while matching PyTorch's
/// `upsample_bilinear2d(..., align_corners=false)`.
fn project_mask_cpu(
    native: &[f32],
    mask_size: usize,
    square: u32,
    image_width: u32,
    image_height: u32,
) -> Mask {
    let empty = Mask {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
        pixels: Vec::new(),
    };
    if mask_size == 0 || square == 0 || image_width == 0 || image_height == 0 {
        return empty;
    }

    let mut min_my = mask_size;
    let mut max_my = 0usize;
    let mut min_mx = mask_size;
    let mut max_mx = 0usize;
    for my in 0..mask_size {
        let row = &native[my * mask_size..(my + 1) * mask_size];
        for (mx, &val) in row.iter().enumerate() {
            if val > 0.0 {
                min_my = min_my.min(my);
                max_my = max_my.max(my);
                min_mx = min_mx.min(mx);
                max_mx = max_mx.max(mx);
            }
        }
    }
    if min_my > max_my || min_mx > max_mx {
        return empty;
    }

    let scale = mask_size as f64 / f64::from(square);
    let last = mask_size - 1;
    let tap = |dst: u32| -> (usize, usize, f32, f32) {
        let coord = ((f64::from(dst) + 0.5) * scale - 0.5).max(0.0);
        let i0 = (coord.floor() as usize).min(last);
        let i1 = (i0 + 1).min(last);
        let w1 = if i0 == i1 {
            0.0
        } else {
            (coord - i0 as f64).clamp(0.0, 1.0) as f32
        };
        (i0, i1, 1.0 - w1, w1)
    };

    let mut y_taps = Vec::new();
    let mut ry0 = image_height;
    let mut ry1 = 0u32;
    for py in 0..image_height {
        let t = tap(py);
        if t.1 >= min_my && t.0 <= max_my {
            ry0 = ry0.min(py);
            ry1 = py + 1;
            y_taps.push((py, t));
        }
    }
    let mut x_taps = Vec::new();
    let mut rx0 = image_width;
    let mut rx1 = 0u32;
    for px in 0..image_width {
        let t = tap(px);
        if t.1 >= min_mx && t.0 <= max_mx {
            rx0 = rx0.min(px);
            rx1 = px + 1;
            x_taps.push((px, t));
        }
    }
    if y_taps.is_empty() || x_taps.is_empty() {
        return empty;
    }

    let span_w = (rx1 - rx0) as usize;
    let span_h = (ry1 - ry0) as usize;
    let mut grid = vec![0u8; span_w * span_h];
    let mut min_x = image_width;
    let mut max_x = 0u32;
    let mut min_y = image_height;
    let mut max_y = 0u32;
    let mut any = false;

    for &(py, (y0, y1, wy0, wy1)) in &y_taps {
        let r0 = &native[y0 * mask_size..(y0 + 1) * mask_size];
        let r1 = &native[y1 * mask_size..(y1 + 1) * mask_size];
        let dst_row = (py - ry0) as usize * span_w;
        for &(px, (x0, x1, wx0, wx1)) in &x_taps {
            let v0 = wx0 * r0[x0] + wx1 * r0[x1];
            let v1 = wx0 * r1[x0] + wx1 * r1[x1];
            if wy0 * v0 + wy1 * v1 > 0.0 {
                grid[dst_row + (px - rx0) as usize] = 255;
                min_x = min_x.min(px);
                max_x = max_x.max(px);
                min_y = min_y.min(py);
                max_y = max_y.max(py);
                any = true;
            }
        }
    }

    if !any {
        return empty;
    }
    let width = max_x - min_x + 1;
    let height = max_y - min_y + 1;
    let mut pixels = Vec::with_capacity(width as usize * height as usize);
    for py in min_y..=max_y {
        let src_start = (py - ry0) as usize * span_w + (min_x - rx0) as usize;
        pixels.extend_from_slice(&grid[src_start..src_start + width as usize]);
    }
    Mask {
        x: min_x,
        y: min_y,
        width,
        height,
        pixels,
    }
}

fn validate_thresholds(thresholds: Thresholds) -> Result<()> {
    for (class, threshold) in [
        ("text", thresholds.text),
        ("onomatopoeia", thresholds.onomatopoeia),
        ("bubble", thresholds.bubble),
        ("panel", thresholds.panel),
    ] {
        ensure!(
            (0.0..=1.0).contains(&threshold),
            "{class} confidence threshold must be between 0 and 1"
        );
    }
    Ok(())
}

/// One query's detection, before `layout` relates them.
#[derive(Debug, Clone)]
pub(super) struct Detection {
    pub(super) label: String,
    pub(super) score: f32,
    pub(super) bbox: [f32; 4],
    pub(super) mask: Mask,
}

#[derive(Debug, Clone)]
pub struct Mask {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Mask {
    #[must_use]
    pub fn contains(&self, x: u32, y: u32) -> bool {
        let Some(local_x) = x.checked_sub(self.x) else {
            return false;
        };
        let Some(local_y) = y.checked_sub(self.y) else {
            return false;
        };
        if local_x >= self.width || local_y >= self.height {
            return false;
        }
        self.pixels
            .get(local_y as usize * self.width as usize + local_x as usize)
            .is_some_and(|value| *value != 0)
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::{
        Thresholds, area_taps, one_label_per_query, preprocess_cpu, project_mask_cpu,
        validate_thresholds,
    };

    #[test]
    fn each_query_keeps_its_text_or_else_its_best_class() {
        // Selections by score: query 3 as onomatopoeia then text, query 5 as
        // a bubble, query 7 as a bubble then a panel.
        let queries = [3, 3, 5, 7, 7];
        let labels = [1, 0, 2, 2, 3];

        assert_eq!(one_label_per_query(&queries, &labels), [1, 2, 3]);
    }

    #[test]
    fn class_thresholds_must_be_probabilities() {
        let thresholds = Thresholds {
            text: 0.25,
            onomatopoeia: 1.1,
            bubble: 0.5,
            panel: 0.5,
        };

        let error = validate_thresholds(thresholds).unwrap_err();
        assert!(error.to_string().contains("onomatopoeia"));
    }

    #[test]
    fn area_taps_sum_to_one_and_preprocess_cpu_letterboxes_white() {
        for (input, output) in [(100, 48), (73, 24), (200, 199)] {
            for taps in area_taps(input, output) {
                let sum: f32 = taps.iter().map(|(_, w)| *w).sum();
                assert!((sum - 1.0).abs() < 1e-4, "{input}->{output} sum={sum}");
            }
        }
        // Rectangular 40x20 image scaled into a 24x24 square -> 24x12 active,
        // rows 12..24 padded with normalized white (255/255).
        let mut img = RgbImage::new(40, 20);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([((x * 5) % 255) as u8, ((y * 11) % 255) as u8, 64]);
        }
        let canvas = preprocess_cpu(&img, 24);
        assert_eq!(canvas.len(), 3 * 24 * 24);
        let white_r = (1.0f32 - 0.485) / 0.229;
        assert!((canvas[15 * 24 + 5] - white_r).abs() < 1e-6);
        assert!((canvas[2 * 24 + 5] - white_r).abs() > 0.1);
    }

    #[test]
    fn project_mask_cpu_produces_tight_projected_mask() {
        let mask_size = 8usize;
        let mut native = vec![-1.0f32; mask_size * mask_size];
        for y in 2..4 {
            for x in 1..3 {
                native[y * mask_size + x] = 2.0;
            }
        }
        let mask = project_mask_cpu(&native, mask_size, 32, 24, 32);
        assert!(mask.width > 0 && mask.height > 0);
        assert_eq!(mask.pixels.len(), (mask.width * mask.height) as usize);
        assert!(mask.pixels.iter().all(|&p| p == 0 || p == 255));
        // Tight bounds: every edge has at least one occupied pixel.
        assert!((0..mask.width).any(|x| mask.contains(mask.x + x, mask.y)));
        assert!((0..mask.width).any(|x| mask.contains(mask.x + x, mask.y + mask.height - 1)));
        assert!((0..mask.height).any(|y| mask.contains(mask.x, mask.y + y)));
        assert!((0..mask.height).any(|y| mask.contains(mask.x + mask.width - 1, mask.y + y)));
    }
}

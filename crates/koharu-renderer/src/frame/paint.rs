//! A page's tree drawn onto vello_gpu: blend modes, opacity, masks and
//! pass-through groups, and each node's glyphs, path, or pixels. The editor
//! and every export draw through this one painter, so they show the same
//! page.

use anyhow::{Context as _, Result};
use koharu_scene::{Blend, MaskMode, Projection};
use kurbo::{Affine, BezPath, Rect, Shape as _};
use vello_gpu::{
    Image, PaintType,
    peniko::{BlendMode, Color, Compose, Extend, Fill, ImageQuality, ImageSampler, Mix},
};

use super::tree::{Content, MaskNode, Node};
use crate::{Drawing, text};

/// Paints `nodes` onto `drawing` through `to_output`, from page pixels to
/// output pixels, within `clip`, a rectangle of output pixels.
pub(super) fn paint(
    nodes: &[Node],
    to_output: Affine,
    clip: Rect,
    drawing: &mut Drawing,
) -> Result<()> {
    let mut painter = Painter {
        to_output,
        clip,
        drawing,
        scopes: vec![Vec::new()],
    };
    painter.nodes(nodes)
}

struct Painter<'d, 'g, 'n> {
    /// From page pixels to output pixels.
    to_output: Affine,
    /// The output rectangle.
    clip: Rect,
    drawing: &'d mut Drawing<'g>,
    /// What each isolated group drew so far, innermost last: a pass-through
    /// group that can't blend straight into its backdrop draws it again.
    scopes: Vec<Vec<&'n Node>>,
}

impl<'n> Painter<'_, '_, 'n> {
    fn nodes(&mut self, nodes: &'n [Node]) -> Result<()> {
        nodes.iter().try_for_each(|node| self.node(node))
    }

    /// `nodes` in a group of their own, after `backdrop`, drawn again.
    fn isolated(&mut self, backdrop: &[&'n Node], nodes: &'n [Node]) -> Result<()> {
        self.scopes.push(Vec::new());
        let drawn = backdrop
            .iter()
            .try_for_each(|node| self.node(node))
            .and_then(|()| self.nodes(nodes));
        self.scopes.pop();
        drawn
    }

    fn node(&mut self, node: &'n Node) -> Result<()> {
        if !node.visible {
            return Ok(());
        }
        let masked = node.masks.iter().any(|mask| mask.visible);
        let group = node.content.is_none();
        if group && node.blend == Blend::PassThrough {
            if !masked && node.opacity >= 1.0 {
                // Children blend straight into the backdrop.
                return self.nodes(&node.children);
            }
            // Children that all blend normally give the same result
            // isolated, as SrcOver is associative, so their backdrop needn't
            // be drawn again under them. Drawing it again under each of a
            // page's masked panels multiplied the work with every panel.
            // Otherwise the group's layer draws the backdrop again under its
            // children, as a non-isolated group includes its backdrop, so its
            // opacity and masks fade between the backdrop and the result.
            let backdrop = match node.children.iter().all(blends_normally) {
                true => Vec::new(),
                false => self.scopes.last().cloned().unwrap_or_default(),
            };
            self.wrap(node, Mix::Normal, |painter| {
                painter.isolated(&backdrop, &node.children)
            })?;
        } else if !masked && node.opacity >= 1.0 && node.blend == Blend::Normal {
            match group {
                true => self.nodes(&node.children)?,
                false => self.content(own(node), node.strokes)?,
            }
        } else {
            self.wrap(node, mix(node.blend), |painter| match group {
                true => painter.isolated(&[], &node.children),
                false => painter.content(own(node), node.strokes),
            })?;
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(node);
        }
        Ok(())
    }

    /// Draws `content` through `map`, a text's strokes too when `strokes`
    /// says so. Only a text draws through a perspective: no scene value puts
    /// one on anything else.
    fn content(&mut self, content: Option<(&Content, Projection)>, strokes: bool) -> Result<()> {
        let Some((content, map)) = content else {
            return Ok(());
        };
        let map = Projection::from(self.to_output) * map;
        let affine = || {
            map.affine()
                .context("only a text draws through a perspective")
        };
        match content {
            Content::Text(layout) => text::draw(self.drawing, layout, map, strokes)?,
            Content::Shape(shape) => {
                let scene = &mut self.drawing.scene;
                scene.set_transform(affine()?);
                if let Some(color) = shape.fill {
                    scene.set_fill_rule(shape.fill_rule);
                    scene.set_paint(color);
                    scene.fill_path(&shape.path);
                }
                if let Some((stroke, color)) = &shape.stroke {
                    scene.set_stroke(stroke.clone());
                    scene.set_paint(*color);
                    scene.stroke_path(&shape.path);
                }
            }
            Content::Pixels(pixels) => {
                let transform = affine()?;
                let scale = transform.determinant().abs().sqrt();
                let largest = self.drawing.gpu.largest_texture();
                let multi = pixels.chunks().len() > 1;
                let coeffs = transform.as_coeffs();
                let axis_aligned =
                    coeffs[1] == 0.0 && coeffs[2] == 0.0 && coeffs[0] != 0.0 && coeffs[3] != 0.0;
                let (sx, sy, tx, ty) = (coeffs[0], coeffs[3], coeffs[4], coeffs[5]);
                for chunk in pixels.chunks() {
                    let bounds = chunk.bounds();
                    if transform
                        .transform_rect_bbox(bounds)
                        .inflate(2.0, 2.0)
                        .intersect(self.clip)
                        .area()
                        <= 0.0
                    {
                        continue;
                    }
                    let (level, to_layer) = chunk.level(scale, largest);
                    let combined = transform * to_layer;
                    let fill = if multi && axis_aligned {
                        // Snap interior chunk seams to integer output pixels so adjacent
                        // chunks meet without an antialiasing gap or double-compositing.
                        let map_x = |x: f64, interior: bool| {
                            let out = sx * x + tx;
                            if interior { out.round() } else { out }
                        };
                        let map_y = |y: f64, interior: bool| {
                            let out = sy * y + ty;
                            if interior { out.round() } else { out }
                        };
                        let x0 = map_x(bounds.x0, chunk.col > 0);
                        let x1 = map_x(bounds.x1, chunk.col + 1 < pixels.cols);
                        let y0 = map_y(bounds.y0, chunk.row > 0);
                        let y1 = map_y(bounds.y1, chunk.row + 1 < pixels.rows);
                        let out_rect = Rect::new(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1));
                        if out_rect.area() <= 0.0 || out_rect.intersect(self.clip).area() <= 0.0 {
                            continue;
                        }
                        combined.inverse().transform_rect_bbox(out_rect)
                    } else {
                        let mut rect = bounds;
                        if multi && pixels.opaque && scale > 0.0 {
                            let pad = 0.5 / scale;
                            if chunk.col > 0 {
                                rect.x0 -= pad;
                            }
                            if chunk.col + 1 < pixels.cols {
                                rect.x1 += pad;
                            }
                            if chunk.row > 0 {
                                rect.y0 -= pad;
                            }
                            if chunk.row + 1 < pixels.rows {
                                rect.y1 += pad;
                            }
                        }
                        to_layer.inverse().transform_rect_bbox(rect)
                    };
                    let image = self.drawing.image(&level)?;
                    let scene = &mut self.drawing.scene;
                    scene.set_transform(combined);
                    scene.set_paint(PaintType::Image(Image {
                        image,
                        sampler: ImageSampler {
                            x_extend: Extend::Pad,
                            y_extend: Extend::Pad,
                            quality: ImageQuality::Medium,
                            alpha: 1.0,
                        },
                    }));
                    // A level may reach past the chunk.
                    scene.fill_rect(&fill);
                }
            }
            Content::Coverage(shape) => {
                let scene = &mut self.drawing.scene;
                scene.set_transform(affine()?);
                scene.set_fill_rule(Fill::NonZero);
                scene.set_paint(Color::WHITE);
                scene.fill_path(shape);
            }
        }
        Ok(())
    }

    /// A layer clipped to `clip`, in output pixels.
    fn push_layer(&mut self, clip: &BezPath, blend: BlendMode, opacity: f32) {
        let scene = &mut self.drawing.scene;
        scene.set_transform(Affine::IDENTITY);
        scene.push_layer(Some(clip), Some(blend), Some(opacity), None, None);
    }

    /// Composites what `draw` draws with the node's blend mode, opacity, and
    /// masks, over the output pixels the node can draw. Past its bounds, and
    /// the two pixels its antialiased and filtered edges reach, a node draws
    /// nothing, which every blend and mask leaves as it was.
    fn wrap(
        &mut self,
        node: &'n Node,
        mix: Mix,
        draw: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let Some(bounds) = node.bounds else {
            return Ok(());
        };
        let clip = self
            .to_output
            .transform_rect_bbox(bounds)
            .inflate(2.0, 2.0)
            .expand()
            .intersect(self.clip);
        if clip.area() <= 0.0 {
            return Ok(());
        }
        let area = clip.to_path(0.1);
        self.push_layer(&area, BlendMode::new(mix, Compose::SrcOver), node.opacity);
        draw(self)?;
        let masks: Vec<&MaskNode> = node.masks.iter().filter(|mask| mask.visible).collect();
        if !masks.is_empty() {
            // The masks build one coverage, and the content keeps only what
            // it covers.
            self.push_layer(&area, BlendMode::new(Mix::Normal, Compose::DestIn), 1.0);
            if masks[0].mode != MaskMode::Add {
                let scene = &mut self.drawing.scene;
                scene.set_paint(Color::WHITE);
                scene.fill_rect(&clip);
            }
            for mask in masks {
                let compose = match mask.mode {
                    MaskMode::Add => Compose::SrcOver,
                    MaskMode::Subtract => Compose::DestOut,
                    MaskMode::Intersect => Compose::DestIn,
                };
                self.push_layer(&area, BlendMode::new(Mix::Normal, compose), 1.0);
                let content = mask.content.as_ref();
                self.content(content.map(|(content, at)| (content, (*at).into())), true)?;
                self.drawing.scene.pop_layer();
            }
            self.drawing.scene.pop_layer();
        }
        self.drawing.scene.pop_layer();
        Ok(())
    }
}

/// What `node` draws itself, and through what.
fn own(node: &Node) -> Option<(&Content, Projection)> {
    node.content.as_ref().map(|(content, map)| (content, *map))
}

/// Whether `node` draws onto its backdrop with normal blending alone, its
/// children included, so isolating it changes nothing.
fn blends_normally(node: &Node) -> bool {
    !node.visible
        || (matches!(node.blend, Blend::Normal | Blend::PassThrough)
            && node.children.iter().all(blends_normally))
}

fn mix(blend: Blend) -> Mix {
    match blend {
        Blend::Normal | Blend::PassThrough => Mix::Normal,
        Blend::Multiply => Mix::Multiply,
        Blend::Screen => Mix::Screen,
        Blend::Overlay => Mix::Overlay,
        Blend::Darken => Mix::Darken,
        Blend::Lighten => Mix::Lighten,
        Blend::ColorDodge => Mix::ColorDodge,
        Blend::ColorBurn => Mix::ColorBurn,
        Blend::HardLight => Mix::HardLight,
        Blend::SoftLight => Mix::SoftLight,
        Blend::Difference => Mix::Difference,
        Blend::Exclusion => Mix::Exclusion,
        Blend::Hue => Mix::Hue,
        Blend::Saturation => Mix::Saturation,
        Blend::Color => Mix::Color,
        Blend::Luminosity => Mix::Luminosity,
    }
}

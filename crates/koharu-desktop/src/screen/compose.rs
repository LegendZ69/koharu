//! The window's frame, drawn with the renderer's device on the window's
//! surface: the canvas's texture in its viewport, then CEF's paint over it,
//! then CEF's popup. CEF's bytes and the canvas's are already sRGB-encoded,
//! so the surface format isn't an sRGB one and nothing converts them.
//!
//! When native macOS 26+ Liquid Glass is active, the frame splits cleanly across
//! two Metal layers sandwiching AppKit's `NSGlassEffectContainerView`s:
//! - Layer 0 (`surface`, opaque): window backing tone + exact 1:1 GPU canvas.
//! - Layer 1 (AppKit `NativeGlassHost`): real `NSGlassEffectView` panels.
//! - Layer 2 (`overlay`, transparent): CEF's premultiplied UI paint + popup.

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use image::RgbaImage;
use koharu_renderer::Gpu;
use kurbo::Rect;
use tokio::sync::oneshot;
use wgpu::rwh::{RawDisplayHandle, RawWindowHandle};
use winit::window::Window;

use super::{
    glass::GlassTone,
    paint::{Paint, Painted},
};

#[cfg(target_os = "linux")]
mod x11;

/// Draws a texture into a rectangle given in normalized device coordinates,
/// as a four-vertex strip.
const SHADER: &str = r"
struct Placement {
    // left, top, right, bottom
    rect: vec4<f32>,
}

@group(0) @binding(0) var<uniform> placement: Placement;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var pixels: sampler;

struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let uv = vec2<f32>(f32(index & 1u), f32(index >> 1u));
    let rect = placement.rect;
    let position = vec2<f32>(mix(rect.x, rect.z, uv.x), mix(rect.y, rect.w, uv.y));
    return Vertex(vec4<f32>(position, 0.0, 1.0), uv);
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(rgb.r),
        srgb_to_linear_channel(rgb.g),
        srgb_to_linear_channel(rgb.b),
    );
}

@fragment
fn fragment(vertex: Vertex) -> @location(0) vec4<f32> {
    return textureSample(source, pixels, vertex.uv);
}

@fragment
fn fragment_hdr_opaque(vertex: Vertex) -> @location(0) vec4<f32> {
    let c = textureSample(source, pixels, vertex.uv);
    return vec4<f32>(srgb_to_linear(max(c.rgb, vec3<f32>(0.0))), c.a);
}

@fragment
fn fragment_hdr_premul(vertex: Vertex) -> @location(0) vec4<f32> {
    let c = textureSample(source, pixels, vertex.uv);
    if (c.a <= 0.0001) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let straight = clamp(c.rgb / c.a, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb_to_linear(straight) * c.a, c.a);
}
";

fn srgb_to_linear_f64(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_color(color: wgpu::Color) -> wgpu::Color {
    wgpu::Color {
        r: srgb_to_linear_f64(color.r),
        g: srgb_to_linear_f64(color.g),
        b: srgb_to_linear_f64(color.b),
        a: color.a,
    }
}

struct OverlaySurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BaseSignature {
    size: (u32, u32),
    tone: GlassTone,
    hdr_active: bool,
    canvas_revision: u64,
    canvas_rect: Option<[u64; 4]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct UiSignature {
    size: (u32, u32),
    frame: u64,
    popup_seq: u64,
    popup_origin: Option<(i32, i32)>,
}

fn rect_bits(rect: Rect) -> [u64; 4] {
    [
        rect.x0.to_bits(),
        rect.y0.to_bits(),
        rect.x1.to_bits(),
        rect.y1.to_bits(),
    ]
}

pub struct Compositor {
    surface: wgpu::Surface<'static>,
    /// Layer 2 transparent Metal surface above AppKit's `NSGlassEffectContainerView`s
    /// for CEF's UI paint and popup when native Liquid Glass is active on macOS 26+.
    overlay: Option<OverlaySurface>,
    /// On X11, the window the surface is on, inside the window's own.
    #[cfg(target_os = "linux")]
    child: Option<Arc<x11::Child>>,
    config: wgpu::SurfaceConfiguration,
    sdr_format: wgpu::TextureFormat,
    supports_hdr_surface: bool,
    hdr_active: bool,
    was_split: bool,
    presented_base: Option<BaseSignature>,
    presented_ui: Option<UiSignature>,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// The canvas, which covers its viewport (SDR).
    opaque: wgpu::RenderPipeline,
    /// CEF's premultiplied paints (SDR).
    blended: wgpu::RenderPipeline,
    /// HDR/EDR linear 16-bit floating-point pipelines (used when `hdr_active`).
    hdr_opaque: Option<wgpu::RenderPipeline>,
    hdr_blended: Option<wgpu::RenderPipeline>,
    canvas: Layer,
    view: Layer,
    popup: Layer,
}

/// One textured rectangle of the frame.
struct Layer {
    placement: wgpu::Buffer,
    source: Option<Source>,
    /// Where it goes this frame, in window pixels; `None` leaves it out.
    rect: Option<Rect>,
}

struct Source {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

impl Compositor {
    pub fn new(gpu: &Gpu, window: Arc<dyn Window>) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let child = x11::Child::new(&window)?.map(Arc::new);
        #[cfg(target_os = "linux")]
        let target = match &child {
            Some(child) => wgpu::SurfaceTarget::from(Arc::clone(child)),
            None => window.into(),
        };
        #[cfg(not(target_os = "linux"))]
        let target = window;
        let surface = gpu
            .instance
            .create_surface(target)
            .context("failed to create the window's surface")?;
        let capabilities = surface.get_capabilities(&gpu.adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|format| !format.is_srgb() && *format != wgpu::TextureFormat::Rgba16Float)
            .or_else(|| {
                capabilities
                    .formats
                    .iter()
                    .copied()
                    .find(|format| !format.is_srgb())
            })
            .context("the window's surface has no format without sRGB encoding")?;
        let supports_hdr_surface = capabilities
            .formats
            .contains(&wgpu::TextureFormat::Rgba16Float);
        let opaque_alpha = if capabilities
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::Opaque)
        {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            wgpu::CompositeAlphaMode::Auto
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 0,
            height: 0,
            desired_maximum_frame_latency: 2,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: opaque_alpha,
            view_formats: Vec::new(),
        };

        let device = &gpu.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("koharu compositor"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        // Every layer is drawn at its own pixel size, so the nearest pixel
        // is the exact one.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("koharu compositor"),
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("koharu compositor"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("koharu compositor"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |target_format, entry, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("koharu compositor"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vertex"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque = pipeline(format, "fragment", wgpu::BlendState::REPLACE);
        let blended = pipeline(
            format,
            "fragment",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        );
        let (hdr_opaque, hdr_blended) = if supports_hdr_surface {
            (
                Some(pipeline(
                    wgpu::TextureFormat::Rgba16Float,
                    "fragment_hdr_opaque",
                    wgpu::BlendState::REPLACE,
                )),
                Some(pipeline(
                    wgpu::TextureFormat::Rgba16Float,
                    "fragment_hdr_premul",
                    wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
                )),
            )
        } else {
            (None, None)
        };

        let layer = || Layer {
            placement: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("koharu compositor placement"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            source: None,
            rect: None,
        };
        Ok(Self {
            surface,
            overlay: None,
            #[cfg(target_os = "linux")]
            child,
            config,
            sdr_format: format,
            supports_hdr_surface,
            hdr_active: false,
            was_split: false,
            presented_base: None,
            presented_ui: None,
            layout,
            sampler,
            opaque,
            blended,
            hdr_opaque,
            hdr_blended,
            canvas: layer(),
            view: layer(),
            popup: layer(),
        })
    }

    /// Whether this window's GPU surface supports 16-bit floating-point HDR/EDR output.
    #[must_use]
    pub fn supports_hdr(&self) -> bool {
        self.supports_hdr_surface
    }

    /// Whether the primary window surface is currently presenting in 16-bit HDR/EDR mode.
    #[must_use]
    pub fn hdr_active(&self) -> bool {
        self.hdr_active
    }

    /// Ensures the Layer 2 transparent UI overlay surface is attached to `handle`
    /// (macOS pass-through `NSView` positioned above `NSGlassEffectContainerView`s).
    pub fn ensure_overlay(&mut self, gpu: &Gpu, handle: RawWindowHandle) -> Result<()> {
        if self.overlay.is_some() {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        let display_handle = RawDisplayHandle::AppKit(wgpu::rwh::AppKitDisplayHandle::new());
        #[cfg(not(target_os = "macos"))]
        let display_handle = {
            let _ = handle;
            return Ok(());
        };
        // SAFETY: `handle` is our live pass-through `NSView` owned by `NativeGlassHost`,
        // which outlives `Compositor` (`Compositor` is dropped before `NativeGlassHost::clear`).
        let surface = unsafe {
            gpu.instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: Some(display_handle),
                    raw_window_handle: handle,
                })
        }
        .context("failed to create the Liquid Glass UI overlay surface")?;
        let capabilities = surface.get_capabilities(&gpu.adapter);
        let alpha_mode = [
            wgpu::CompositeAlphaMode::PostMultiplied,
            wgpu::CompositeAlphaMode::PreMultiplied,
        ]
        .into_iter()
        .find(|mode| capabilities.alpha_modes.contains(mode))
        .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: self.sdr_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 0,
            height: 0,
            desired_maximum_frame_latency: 2,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode,
            view_formats: Vec::new(),
        };
        self.overlay = Some(OverlaySurface { surface, config });
        Ok(())
    }

    /// Draws a frame of the window's `size`, from CEF's latest paints and
    /// the canvas's texture in its viewport, and answers `captures` with it.
    ///
    /// In 3-layer native Liquid Glass mode, Layer 0 (`surface`, backing tone +
    /// canvas) and Layer 2 (`overlay`, CEF UI + popup) track dirty signatures
    /// independently so CEF-only UI updates do not re-present Layer 0 or force
    /// macOS WindowServer to recompute `NSGlassEffectView` refraction passes,
    /// and canvas-only pans/zooms do not re-present Layer 2.
    #[allow(clippy::too_many_arguments)]
    pub fn present(
        &mut self,
        gpu: &Gpu,
        window: &dyn Window,
        size: (u32, u32),
        native_glass: bool,
        want_hdr: bool,
        tone: GlassTone,
        painted: &mut Painted,
        canvas: Option<(&wgpu::Texture, Rect)>,
        canvas_revision: u64,
        captures: Vec<oneshot::Sender<RgbaImage>>,
    ) -> Result<()> {
        let split_layers = native_glass && self.overlay.is_some();
        if split_layers != self.was_split {
            self.was_split = split_layers;
            self.presented_base = None;
            self.presented_ui = None;
        }
        let next_hdr = want_hdr && self.supports_hdr_surface;
        let next_format = if next_hdr {
            wgpu::TextureFormat::Rgba16Float
        } else {
            self.sdr_format
        };
        let needs_reconfigure =
            (self.config.width, self.config.height) != size || self.config.format != next_format;
        if needs_reconfigure {
            (self.config.width, self.config.height) = size;
            self.config.format = next_format;
            self.hdr_active = next_hdr;
            self.presented_base = None;
            if !split_layers {
                self.presented_ui = None;
            }
            #[cfg(target_os = "linux")]
            if let Some(child) = &self.child {
                child.resize(size)?;
            }
            self.configure(gpu)?;
            super::hdr::apply_metal_layer(window, self.hdr_active);
        }
        if split_layers
            && let Some(overlay) = &mut self.overlay
            && (overlay.config.width, overlay.config.height) != size
        {
            (overlay.config.width, overlay.config.height) = size;
            self.presented_ui = None;
            Self::configure_surface(gpu, &overlay.surface, &overlay.config)?;
        }

        let base_sig = BaseSignature {
            size,
            tone,
            hdr_active: self.hdr_active,
            canvas_revision,
            canvas_rect: canvas.map(|(_, rect)| rect_bits(rect)),
        };
        let software_dirty = painted.view.as_ref().is_some_and(|p| !p.dirty.is_empty())
            || painted.popup.as_ref().is_some_and(|p| !p.dirty.is_empty());
        let ui_sig = UiSignature {
            size,
            frame: painted.frame,
            popup_seq: painted.popup_seq,
            popup_origin: painted.popup_origin,
        };
        let base_dirty = self.presented_base != Some(base_sig);
        let ui_dirty = software_dirty || self.presented_ui != Some(ui_sig);

        if !base_dirty && !ui_dirty && captures.is_empty() {
            return Ok(());
        }

        if ui_dirty || !captures.is_empty() {
            self.view.rect = match &painted.view_frame {
                Some(frame) => self
                    .view
                    .frame(gpu, &self.layout, &self.sampler, frame, (0, 0)),
                None => self.view.upload(
                    gpu,
                    &self.layout,
                    &self.sampler,
                    painted.view.as_mut(),
                    (0, 0),
                )?,
            };
            self.popup.rect = match (painted.popup_origin, &painted.popup_frame) {
                (Some(origin), Some(frame)) => {
                    self.popup
                        .frame(gpu, &self.layout, &self.sampler, frame, origin)
                }
                (Some(origin), None) => self.popup.upload(
                    gpu,
                    &self.layout,
                    &self.sampler,
                    painted.popup.as_mut(),
                    origin,
                )?,
                (None, _) => None,
            };
            for layer in [&self.view, &self.popup] {
                layer.place(gpu, size);
            }
        }
        if base_dirty || !captures.is_empty() {
            self.canvas.rect = None;
            if let Some((texture, viewport)) = canvas {
                self.canvas.show(gpu, &self.layout, &self.sampler, texture);
                self.canvas.rect = Some(viewport);
            }
            self.canvas.place(gpu, size);
        }

        let sdr_clear = tone.clear_color();
        let surface_clear = if self.hdr_active {
            linear_color(sdr_clear)
        } else {
            sdr_clear
        };
        if split_layers {
            let base_frame = if base_dirty {
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Some(frame),
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
                    wgpu::CurrentSurfaceTexture::Outdated => {
                        self.presented_base = None;
                        self.configure(gpu)?;
                        return Ok(());
                    }
                    wgpu::CurrentSurfaceTexture::Lost => bail!("the window's surface was lost"),
                    wgpu::CurrentSurfaceTexture::Validation => {
                        bail!("the window's surface failed validation")
                    }
                }
            } else {
                None
            };
            let ui_frame = if ui_dirty {
                let overlay = self.overlay.as_ref().expect("checked above");
                match overlay.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Some(frame),
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
                    wgpu::CurrentSurfaceTexture::Outdated => {
                        self.presented_ui = None;
                        Self::configure_surface(gpu, &overlay.surface, &overlay.config)?;
                        return Ok(());
                    }
                    wgpu::CurrentSurfaceTexture::Lost => {
                        bail!("the Liquid Glass overlay surface was lost")
                    }
                    wgpu::CurrentSurfaceTexture::Validation => {
                        bail!("the Liquid Glass overlay surface failed validation")
                    }
                }
            } else {
                None
            };
            match (base_frame, ui_frame) {
                (Some(base_frame), Some(ui_frame)) => {
                    let base_target = base_frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    let ui_target = ui_frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    self.draw_split(gpu, &base_target, &ui_target, surface_clear);
                    gpu.queue.present(base_frame);
                    gpu.queue.present(ui_frame);
                    self.presented_base = Some(base_sig);
                    self.presented_ui = Some(ui_sig);
                }
                (Some(base_frame), None) => {
                    let base_target = base_frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    self.draw_base_only(gpu, &base_target, surface_clear);
                    gpu.queue.present(base_frame);
                    self.presented_base = Some(base_sig);
                }
                (None, Some(ui_frame)) => {
                    let ui_target = ui_frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    self.draw_ui_only(gpu, &ui_target);
                    gpu.queue.present(ui_frame);
                    self.presented_ui = Some(ui_sig);
                }
                (None, None) => {}
            }
        } else if base_dirty || ui_dirty {
            let base_frame = match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame)
                | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                    return Ok(());
                }
                wgpu::CurrentSurfaceTexture::Outdated => {
                    self.presented_base = None;
                    self.presented_ui = None;
                    self.configure(gpu)?;
                    return Ok(());
                }
                wgpu::CurrentSurfaceTexture::Lost => bail!("the window's surface was lost"),
                wgpu::CurrentSurfaceTexture::Validation => {
                    bail!("the window's surface failed validation")
                }
            };
            let target = base_frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            self.draw_combined(gpu, &target, surface_clear, self.hdr_active);
            gpu.queue.present(base_frame);
            self.presented_base = Some(base_sig);
            self.presented_ui = Some(ui_sig);
        }

        if !captures.is_empty() {
            let image = self.capture(gpu, size, sdr_clear)?;
            for capture in captures {
                let _ = capture.send(image.clone());
            }
        }
        Ok(())
    }

    fn configure(&self, gpu: &Gpu) -> Result<()> {
        Self::configure_surface(gpu, &self.surface, &self.config)
    }

    /// Configures `surface` for `config`. wgpu reports a failed configure
    /// to the device rather than to the call, and drops the configuration
    /// first, so the surface it leaves unconfigured would panic on the next
    /// frame; this fails instead.
    fn configure_surface(
        gpu: &Gpu,
        surface: &wgpu::Surface<'static>,
        config: &wgpu::SurfaceConfiguration,
    ) -> Result<()> {
        gpu.catch(|| {
            surface.configure(&gpu.device, config);
            Ok(())
        })
    }

    fn encode_base_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        base_target: &wgpu::TextureView,
        clear: wgpu::Color,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("koharu compositor layer 0 (canvas)"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: base_target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let (Some(source), Some(_)) = (&self.canvas.source, self.canvas.rect) {
            let opaque = if self.hdr_active {
                self.hdr_opaque.as_ref().unwrap_or(&self.opaque)
            } else {
                &self.opaque
            };
            pass.set_pipeline(opaque);
            pass.set_bind_group(0, &source.bind_group, &[]);
            pass.draw(0..4, 0..1);
        }
    }

    fn encode_ui_pass(&self, encoder: &mut wgpu::CommandEncoder, ui_target: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("koharu compositor layer 2 (cef ui)"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ui_target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for layer in [&self.view, &self.popup] {
            if let (Some(source), Some(_)) = (&layer.source, layer.rect) {
                pass.set_pipeline(&self.blended);
                pass.set_bind_group(0, &source.bind_group, &[]);
                pass.draw(0..4, 0..1);
            }
        }
    }

    /// Native 3-layer Liquid Glass frame: Layer 0 draws the opaque window backing
    /// and GPU canvas; Layer 2 draws CEF's transparent UI + popup above AppKit's
    /// `NSGlassEffectContainerView`s in a single command buffer submission.
    fn draw_split(
        &self,
        gpu: &Gpu,
        base_target: &wgpu::TextureView,
        ui_target: &wgpu::TextureView,
        clear: wgpu::Color,
    ) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("koharu compositor (split)"),
            });
        self.encode_base_pass(&mut encoder, base_target, clear);
        self.encode_ui_pass(&mut encoder, ui_target);
        gpu.queue.submit([encoder.finish()]);
    }

    fn draw_base_only(&self, gpu: &Gpu, base_target: &wgpu::TextureView, clear: wgpu::Color) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("koharu compositor (base)"),
            });
        self.encode_base_pass(&mut encoder, base_target, clear);
        gpu.queue.submit([encoder.finish()]);
    }

    fn draw_ui_only(&self, gpu: &Gpu, ui_target: &wgpu::TextureView) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("koharu compositor (ui)"),
            });
        self.encode_ui_pass(&mut encoder, ui_target);
        gpu.queue.submit([encoder.finish()]);
    }

    /// Single-layer frame used when Liquid Glass is Off, on non-macOS, and for `capture`.
    fn draw_combined(&self, gpu: &Gpu, target: &wgpu::TextureView, clear: wgpu::Color, hdr: bool) {
        let opaque = if hdr {
            self.hdr_opaque.as_ref().unwrap_or(&self.opaque)
        } else {
            &self.opaque
        };
        let blended = if hdr {
            self.hdr_blended.as_ref().unwrap_or(&self.blended)
        } else {
            &self.blended
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("koharu compositor"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("koharu compositor"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let (Some(source), Some(_)) = (&self.canvas.source, self.canvas.rect) {
                pass.set_pipeline(opaque);
                pass.set_bind_group(0, &source.bind_group, &[]);
                pass.draw(0..4, 0..1);
            }
            for layer in [&self.view, &self.popup] {
                if let (Some(source), Some(_)) = (&layer.source, layer.rect) {
                    pass.set_pipeline(blended);
                    pass.set_bind_group(0, &source.bind_group, &[]);
                    pass.draw(0..4, 0..1);
                }
            }
        }
        gpu.queue.submit([encoder.finish()]);
    }

    /// The frame again, drawn into a texture and read back as RGBA.
    fn capture(
        &self,
        gpu: &Gpu,
        (width, height): (u32, u32),
        clear: wgpu::Color,
    ) -> Result<RgbaImage> {
        let texture = gpu.catch(|| {
            Ok(gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("koharu capture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.sdr_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }))
        })?;
        self.draw_combined(
            gpu,
            &texture.create_view(&wgpu::TextureViewDescriptor::default()),
            clear,
            false,
        );
        let mut image = gpu.read_texture(&texture)?;
        match self.sdr_format {
            wgpu::TextureFormat::Rgba8Unorm => {}
            wgpu::TextureFormat::Bgra8Unorm => {
                for pixel in image.pixels_mut() {
                    pixel.0.swap(0, 2);
                }
            }
            format => bail!("can't read a {format:?} frame back"),
        }
        Ok(image)
    }
}

impl Layer {
    /// Uploads what changed of `paint`, drawn at `origin`, and answers where
    /// it goes; a new texture takes all of it. Fails when the GPU has no
    /// memory for a new one, which the layer then doesn't keep.
    fn upload(
        &mut self,
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        paint: Option<&mut Paint>,
        origin: (i32, i32),
    ) -> Result<Option<Rect>> {
        let Some(paint) = paint else {
            return Ok(None);
        };
        // A shared frame's texture, which takes no uploads, is replaced too.
        let sized = self.source.as_ref().is_some_and(|source| {
            (source.texture.width(), source.texture.height()) == (paint.width, paint.height)
                && source
                    .texture
                    .usage()
                    .contains(wgpu::TextureUsages::COPY_DST)
        });
        if !sized {
            let texture = gpu.catch(|| {
                Ok(gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("koharu web paint"),
                    size: wgpu::Extent3d {
                        width: paint.width,
                        height: paint.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Bgra8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                }))
            })?;
            self.source = Some(self.source(gpu, layout, sampler, texture));
            paint.dirty.clear();
            paint.dirty.push(super::paint::PixelRect {
                x: 0,
                y: 0,
                width: paint.width,
                height: paint.height,
            });
        }
        let Some(source) = self.source.as_ref() else {
            return Ok(None);
        };
        let stride = paint.width * 4;
        for rect in paint.dirty.drain(..) {
            let start = (rect.y * stride + rect.x * 4) as usize;
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &source.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: rect.x,
                        y: rect.y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &paint.bytes[start..],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: rect.width,
                    height: rect.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let (x, y) = (f64::from(origin.0), f64::from(origin.1));
        Ok(Some(Rect::new(
            x,
            y,
            x + f64::from(paint.width),
            y + f64::from(paint.height),
        )))
    }

    /// Samples `frame`, a frame CEF shared, drawn at `origin`, and answers
    /// where it goes.
    fn frame(
        &mut self,
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        frame: &wgpu::Texture,
        origin: (i32, i32),
    ) -> Option<Rect> {
        self.show(gpu, layout, sampler, frame);
        let (x, y) = (f64::from(origin.0), f64::from(origin.1));
        Some(Rect::new(
            x,
            y,
            x + f64::from(frame.width()),
            y + f64::from(frame.height()),
        ))
    }

    /// Samples `texture`, which the canvas owns and replaces when its
    /// viewport's size changes.
    fn show(
        &mut self,
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        texture: &wgpu::Texture,
    ) {
        if self
            .source
            .as_ref()
            .is_none_or(|source| source.texture != *texture)
        {
            self.source = Some(self.source(gpu, layout, sampler, texture.clone()));
        }
    }

    fn source(
        &self,
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        texture: wgpu::Texture,
    ) -> Source {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("koharu compositor"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.placement.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        Source {
            texture,
            bind_group,
        }
    }

    /// Writes where the layer goes, in normalized device coordinates of a
    /// frame of `size`; the rasterizer clips what lies outside.
    fn place(&self, gpu: &Gpu, (width, height): (u32, u32)) {
        let Some(rect) = self.rect else { return };
        let (width, height) = (f64::from(width), f64::from(height));
        let ndc = [
            rect.x0 / width * 2.0 - 1.0,
            1.0 - rect.y0 / height * 2.0,
            rect.x1 / width * 2.0 - 1.0,
            1.0 - rect.y1 / height * 2.0,
        ]
        .map(|value| value as f32);
        let bytes: Vec<u8> = ndc.iter().flat_map(|value| value.to_le_bytes()).collect();
        gpu.queue.write_buffer(&self.placement, 0, &bytes);
    }
}

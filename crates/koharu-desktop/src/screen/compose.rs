//! The window's frame, drawn with the renderer's device on the window's
//! surface: the canvas's texture in its viewport, then CEF's paint over it,
//! then CEF's popup. CEF's bytes and the canvas's are already sRGB-encoded,
//! so the surface format isn't an sRGB one and nothing converts them.

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use image::RgbaImage;
use koharu_renderer::Gpu;
use kurbo::Rect;
use tokio::sync::oneshot;
use winit::window::Window;

use super::{
    glass::{GlassRegion, GlassStyle},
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

@fragment
fn fragment(vertex: Vertex) -> @location(0) vec4<f32> {
    return textureSample(source, pixels, vertex.uv);
}
";

/// Draws a frosted, refracting Liquid Glass backdrop over the canvas texture
/// inside a rounded rectangle, before CEF paints its floating UI on top.
const GLASS_SHADER: &str = r"
struct GlassUniforms {
    // Clipped draw quad in physical window pixels: (x0, y0, x1, y1)
    quad: vec4<f32>,
    // Full rounded-rect region in physical window pixels: (x0, y0, x1, y1)
    region: vec4<f32>,
    // Canvas viewport in physical window pixels: (x0, y0, x1, y1)
    canvas: vec4<f32>,
    // (window_width, window_height, corner_radius_px, scale_factor)
    metrics: vec4<f32>,
    // (blur_radius_px, refract_px, saturation, is_dark)
    params: vec4<f32>,
    // (rim_intensity, chromatic_px, is_clear, _pad)
    optics: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: GlassUniforms;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct GlassVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) pixel: vec2<f32>,
}

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> GlassVertex {
    let uv = vec2<f32>(f32(index & 1u), f32(index >> 1u));
    let px = mix(u.quad.x, u.quad.z, uv.x);
    let py = mix(u.quad.y, u.quad.w, uv.y);
    let ndc = vec2<f32>(
        px / u.metrics.x * 2.0 - 1.0,
        1.0 - py / u.metrics.y * 2.0,
    );
    return GlassVertex(vec4<f32>(ndc, 0.0, 1.0), vec2<f32>(px, py));
}

// Precomputed 13-tap normalized Vogel disk Gaussian kernel: (dx, dy, weight).
// Eliminates per-fragment sin/cos/sqrt/exp calls and halves texture bandwidth.
const VOGEL_13: array<vec3<f32>, 13> = array<vec3<f32>, 13>(
    vec3<f32>( 0.071068,  0.182787, 0.175086),
    vec3<f32>(-0.304622, -0.150300, 0.147828),
    vec3<f32>( 0.421051, -0.122571, 0.124813),
    vec3<f32>(-0.269389,  0.443464, 0.105381),
    vec3<f32>(-0.114429, -0.577113, 0.088975),
    vec3<f32>( 0.524260,  0.385004, 0.075123),
    vec3<f32>(-0.702972,  0.076361, 0.063427),
    vec3<f32>( 0.501389, -0.570554, 0.053552),
    vec3<f32>( 0.016709,  0.808435, 0.045215),
    vec3<f32>(-0.590345, -0.618274, 0.038176),
    vec3<f32>( 0.896708,  0.060055, 0.032232),
    vec3<f32>(-0.734429,  0.587562, 0.027214),
    vec3<f32>( 0.150811, -0.968914, 0.022977),
);

fn sd_rounded_box(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - (half_size - vec2<f32>(radius));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

@fragment
fn fragment(v: GlassVertex) -> @location(0) vec4<f32> {
    let center = 0.5 * (u.region.xy + u.region.zw);
    let half_size = 0.5 * (u.region.zw - u.region.xy);
    let radius = min(u.metrics.z, min(half_size.x, half_size.y));
    let rel = v.pixel - center;
    let d = sd_rounded_box(rel, half_size, radius);
    let mask = smoothstep(0.5, -0.5, d);
    if mask <= 0.001 {
        discard;
    }

    let scale = max(u.metrics.w, 1.0);
    let gx = sd_rounded_box(rel + vec2<f32>(1.0, 0.0), half_size, radius)
           - sd_rounded_box(rel - vec2<f32>(1.0, 0.0), half_size, radius);
    let gy = sd_rounded_box(rel + vec2<f32>(0.0, 1.0), half_size, radius)
           - sd_rounded_box(rel - vec2<f32>(0.0, 1.0), half_size, radius);
    let n = normalize(vec2<f32>(gx, gy) + vec2<f32>(1e-5, 0.0));

    let bevel_width = clamp(min(half_size.x, half_size.y) * 0.48, 8.0 * scale, 20.0 * scale);
    let edge_t = clamp(1.0 + d / bevel_width, 0.0, 1.0);
    let lens = edge_t * edge_t * (3.0 - 2.0 * edge_t);
    let curve = lens * lens;

    let canvas_size = max(u.canvas.zw - u.canvas.xy, vec2<f32>(1.0));
    let px_to_uv = 1.0 / canvas_size;
    let base_uv = (v.pixel - u.canvas.xy) * px_to_uv;
    let refracted_uv = base_uv - n * (u.params.y * curve) * px_to_uv;

    // 13-tap precomputed Vogel disk Gaussian blur over the refracted canvas pixels.
    let blur_uv = u.params.x * px_to_uv;
    var rgb = vec3<f32>(0.0);
    for (var i: i32 = 0; i < 13; i = i + 1) {
        let tap = VOGEL_13[i];
        let sample_uv = clamp(refracted_uv + tap.xy * blur_uv, vec2<f32>(0.001), vec2<f32>(0.999));
        rgb += textureSampleLevel(source, linear_sampler, sample_uv, 0.0).rgb * tap.z;
    }

    // Subtle crystal chromatic dispersion right along the curved lens rim.
    if curve > 0.02 && u.optics.y > 0.0 {
        let disp = n * (u.optics.y * curve) * px_to_uv;
        let uv_r = clamp(refracted_uv + disp, vec2<f32>(0.001), vec2<f32>(0.999));
        let uv_b = clamp(refracted_uv - disp, vec2<f32>(0.001), vec2<f32>(0.999));
        let r_sample = textureSampleLevel(source, linear_sampler, uv_r, 0.0).r;
        let b_sample = textureSampleLevel(source, linear_sampler, uv_b, 0.0).b;
        let disp_mix = curve * 0.38;
        rgb.r = mix(rgb.r, r_sample, disp_mix);
        rgb.b = mix(rgb.b, b_sample, disp_mix);
    }

    // Vibrancy lift so artwork colors glow through the glass without turning muddy.
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = clamp(mix(vec3<f32>(luma), rgb, u.params.z), vec3<f32>(0.0), vec3<f32>(1.0));

    // Directional Fresnel specular highlight along the curved rim.
    let rim = smoothstep(2.5 * scale, 0.0, -d);
    let top_light = max(0.0, dot(n, normalize(vec2<f32>(-0.45, -0.89))));
    let bot_light = max(0.0, dot(n, normalize(vec2<f32>(0.45, 0.89))));
    let specular = rim * (0.24 + 0.76 * pow(top_light, 1.6) + 0.30 * pow(bot_light, 2.0)) * u.optics.x;
    rgb = clamp(rgb + vec3<f32>(specular), vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(rgb, mask);
}
";

const MAX_GLASS_REGIONS: usize = 24;
const GLASS_UNIFORM_STRIDE: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GlassUniforms {
    quad: [f32; 4],
    region: [f32; 4],
    canvas: [f32; 4],
    metrics: [f32; 4],
    params: [f32; 4],
    optics: [f32; 4],
}

pub struct Compositor {
    surface: wgpu::Surface<'static>,
    /// On X11, the window the surface is on, inside the window's own.
    #[cfg(target_os = "linux")]
    child: Option<Arc<x11::Child>>,
    config: wgpu::SurfaceConfiguration,
    /// Preferred alpha mode when Liquid Glass makes window chrome translucent.
    transparent_alpha: Option<wgpu::CompositeAlphaMode>,
    /// Preferred alpha mode when Liquid Glass is disabled.
    opaque_alpha: wgpu::CompositeAlphaMode,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// The canvas, which covers its viewport.
    opaque: wgpu::RenderPipeline,
    /// CEF's premultiplied paints.
    blended: wgpu::RenderPipeline,
    /// Liquid Glass pass refracting and blurring `canvas` under floating UI.
    glass_pipeline: wgpu::RenderPipeline,
    glass_layout: wgpu::BindGroupLayout,
    glass_sampler: wgpu::Sampler,
    glass_uniforms: wgpu::Buffer,
    glass_uniform_cache: Vec<u8>,
    glass_source: Option<GlassSource>,
    glass_count: usize,
    glass_style: GlassStyle,
    canvas: Layer,
    view: Layer,
    popup: Layer,
}

struct GlassSource {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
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
            .find(|format| !format.is_srgb())
            .context("the window's surface has no format without sRGB encoding")?;
        let opaque_alpha = if capabilities
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::Opaque)
        {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            wgpu::CompositeAlphaMode::Auto
        };
        let transparent_alpha = [
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::PostMultiplied,
        ]
        .into_iter()
        .find(|mode| capabilities.alpha_modes.contains(mode));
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
                    visibility: wgpu::ShaderStages::VERTEX,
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
        let pipeline = |blend: wgpu::BlendState| {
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
                    entry_point: Some("fragment"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque = pipeline(wgpu::BlendState::REPLACE);
        let blended = pipeline(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);

        let glass_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("koharu liquid glass"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<GlassUniforms>() as u64,
                        ),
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
        let glass_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("koharu liquid glass"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let glass_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("koharu liquid glass"),
            source: wgpu::ShaderSource::Wgsl(GLASS_SHADER.into()),
        });
        let glass_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("koharu liquid glass"),
                bind_group_layouts: &[Some(&glass_layout)],
                immediate_size: 0,
            });
        // Blends refracted RGB over the canvas while preserving destination
        // alpha (1.0), so the canvas viewport never leaks desktop transparency.
        let glass_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let glass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("koharu liquid glass"),
            layout: Some(&glass_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &glass_module,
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
                module: &glass_module,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(glass_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let glass_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("koharu liquid glass uniforms"),
            size: (MAX_GLASS_REGIONS * GLASS_UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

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
            #[cfg(target_os = "linux")]
            child,
            config,
            transparent_alpha,
            opaque_alpha,
            layout,
            sampler,
            opaque,
            blended,
            glass_pipeline,
            glass_layout,
            glass_sampler,
            glass_uniforms,
            glass_uniform_cache: Vec::new(),
            glass_source: None,
            glass_count: 0,
            glass_style: GlassStyle::Off,
            canvas: layer(),
            view: layer(),
            popup: layer(),
        })
    }

    /// Draws a frame of the window's `size`, from CEF's latest paints and
    /// the canvas's texture in its viewport, and answers `captures` with it.
    #[allow(clippy::too_many_arguments)]
    pub fn present(
        &mut self,
        gpu: &Gpu,
        size: (u32, u32),
        scale: f64,
        glass_style: GlassStyle,
        glass_dark: bool,
        glass_regions: &[GlassRegion],
        painted: &mut Painted,
        canvas: Option<(&wgpu::Texture, Rect)>,
        captures: Vec<oneshot::Sender<RgbaImage>>,
    ) -> Result<()> {
        let wanted_alpha = if glass_style.is_enabled() {
            self.transparent_alpha.unwrap_or(self.opaque_alpha)
        } else {
            self.opaque_alpha
        };
        self.glass_style = glass_style;
        let size_changed = (self.config.width, self.config.height) != size;
        let alpha_changed = self.config.alpha_mode != wanted_alpha;
        if size_changed || alpha_changed {
            (self.config.width, self.config.height) = size;
            self.config.alpha_mode = wanted_alpha;
            #[cfg(target_os = "linux")]
            if size_changed && let Some(child) = &self.child {
                child.resize(size)?;
            }
            self.configure(gpu)?;
        }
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
        self.canvas.rect = None;
        self.glass_count = 0;
        if let Some((texture, viewport)) = canvas {
            self.canvas.show(gpu, &self.layout, &self.sampler, texture);
            self.canvas.rect = Some(viewport);
            if glass_style.is_enabled() && !glass_regions.is_empty() {
                self.prepare_glass(
                    gpu,
                    texture,
                    size,
                    viewport,
                    scale as f32,
                    glass_style,
                    glass_dark,
                    glass_regions,
                );
            }
        }
        for layer in [&self.canvas, &self.view, &self.popup] {
            layer.place(gpu, size);
        }

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            // Nothing to draw on now; the next redraw tries again.
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.configure(gpu)?;
                return Ok(());
            }
            // A lost surface takes a new one, as wgpu documents, and so does
            // one failing validation: the caller draws on a new one.
            wgpu::CurrentSurfaceTexture::Lost => bail!("the window's surface was lost"),
            wgpu::CurrentSurfaceTexture::Validation => {
                bail!("the window's surface failed validation")
            }
        };
        let target = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.draw(gpu, &target);
        gpu.queue.present(frame);

        if !captures.is_empty() {
            let image = self.capture(gpu, size)?;
            for capture in captures {
                let _ = capture.send(image.clone());
            }
        }
        Ok(())
    }

    /// Configures the surface for `config`. wgpu reports a failed configure
    /// to the device rather than to the call, and drops the configuration
    /// first, so the surface it leaves unconfigured would panic on the next
    /// frame; this fails instead.
    fn configure(&self, gpu: &Gpu) -> Result<()> {
        gpu.catch(|| {
            self.surface.configure(&gpu.device, &self.config);
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_glass(
        &mut self,
        gpu: &Gpu,
        canvas_texture: &wgpu::Texture,
        (width, height): (u32, u32),
        viewport: Rect,
        scale: f32,
        style: GlassStyle,
        dark: bool,
        regions: &[GlassRegion],
    ) {
        if self
            .glass_source
            .as_ref()
            .is_none_or(|source| source.texture != *canvas_texture)
        {
            let view = canvas_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group =
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("koharu liquid glass"),
                    layout: &self.glass_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.glass_uniforms,
                                offset: 0,
                                size: wgpu::BufferSize::new(
                                    std::mem::size_of::<GlassUniforms>() as u64
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.glass_sampler),
                        },
                    ],
                });
            self.glass_source = Some(GlassSource {
                texture: canvas_texture.clone(),
                bind_group,
            });
        }

        let is_clear = style == GlassStyle::Clear;
        let blur_px = if is_clear { 7.0 } else { 15.0 } * scale;
        let refract_px = if is_clear { 11.0 } else { 8.5 } * scale;
        let saturation = if is_clear { 1.12 } else { 1.22 };
        let rim_intensity = match (is_clear, dark) {
            (true, true) => 0.22,
            (true, false) => 0.30,
            (false, true) => 0.16,
            (false, false) => 0.24,
        };
        let chromatic_px = if is_clear { 2.0 } else { 1.4 } * scale;

        let cx0 = viewport.x0 as f32;
        let cy0 = viewport.y0 as f32;
        let cx1 = viewport.x1 as f32;
        let cy1 = viewport.y1 as f32;
        let mut staged = [0u8; MAX_GLASS_REGIONS * GLASS_UNIFORM_STRIDE];
        let mut count = 0usize;

        for region in regions {
            if count >= MAX_GLASS_REGIONS {
                break;
            }
            let rx0 = region.x * scale;
            let ry0 = region.y * scale;
            let rx1 = (region.x + region.width) * scale;
            let ry1 = (region.y + region.height) * scale;
            let qx0 = rx0.max(cx0);
            let qy0 = ry0.max(cy0);
            let qx1 = rx1.min(cx1);
            let qy1 = ry1.min(cy1);
            if qx1 - qx0 < 1.0 || qy1 - qy0 < 1.0 {
                continue;
            }
            let uniforms = GlassUniforms {
                quad: [qx0, qy0, qx1, qy1],
                region: [rx0, ry0, rx1, ry1],
                canvas: [cx0, cy0, cx1, cy1],
                metrics: [width as f32, height as f32, region.radius * scale, scale],
                params: [blur_px, refract_px, saturation, f32::from(dark)],
                optics: [rim_intensity, chromatic_px, f32::from(is_clear), 0.0],
            };
            let bytes = bytemuck::bytes_of(&uniforms);
            let offset = count * GLASS_UNIFORM_STRIDE;
            staged[offset..offset + bytes.len()].copy_from_slice(bytes);
            count += 1;
        }
        if count > 0 {
            let bytes = &staged[..count * GLASS_UNIFORM_STRIDE];
            if self.glass_uniform_cache.as_slice() != bytes {
                gpu.queue.write_buffer(&self.glass_uniforms, 0, bytes);
                self.glass_uniform_cache.clear();
                self.glass_uniform_cache.extend_from_slice(bytes);
            }
        }
        self.glass_count = count;
    }

    fn draw(&self, gpu: &Gpu, target: &wgpu::TextureView) {
        let clear = if self.glass_style.is_enabled() && self.transparent_alpha.is_some() {
            wgpu::Color::TRANSPARENT
        } else {
            wgpu::Color::BLACK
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
                pass.set_pipeline(&self.opaque);
                pass.set_bind_group(0, &source.bind_group, &[]);
                pass.draw(0..4, 0..1);
                if self.glass_count > 0
                    && let Some(glass) = &self.glass_source
                {
                    pass.set_pipeline(&self.glass_pipeline);
                    for index in 0..self.glass_count {
                        let offset = (index * GLASS_UNIFORM_STRIDE) as u32;
                        pass.set_bind_group(0, &glass.bind_group, &[offset]);
                        pass.draw(0..4, 0..1);
                    }
                }
            }
            for layer in [&self.view, &self.popup] {
                if let (Some(source), Some(_)) = (&layer.source, layer.rect) {
                    pass.set_pipeline(&self.blended);
                    pass.set_bind_group(0, &source.bind_group, &[]);
                    pass.draw(0..4, 0..1);
                }
            }
        }
        gpu.queue.submit([encoder.finish()]);
    }

    /// The frame again, drawn into a texture and read back as RGBA.
    fn capture(&self, gpu: &Gpu, (width, height): (u32, u32)) -> Result<RgbaImage> {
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
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }))
        })?;
        self.draw(
            gpu,
            &texture.create_view(&wgpu::TextureViewDescriptor::default()),
        );
        let mut image = gpu.read_texture(&texture)?;
        match self.config.format {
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

//! The main window: one webview rendering off-screen in CEF over the native
//! canvas, composited with wgpu on the window's own surface, and the
//! window's input routed to one or the other.
//!
//! The main thread owns all of it. CEF's UI thread is the event loop's: the
//! runtime drives CEF through its external message pump, so the render
//! handler, the cursor handler, and `on_window_event` all run there, and
//! other threads reach the window through `Screen`, whose changes run there
//! in the order asked. CEF may call the render handler back from inside a
//! call into it, so nothing borrows the window across a call into CEF.

mod compose;
mod glass;
mod hdr;
mod input;
mod keys;
mod lockstep;
mod pace;
mod paint;
mod refresh;
mod shared;

use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, Once, OnceLock},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result};
use image::RgbaImage;
use indoc::indoc;
use koharu_canvas::{
    Brush, Camera, Canvas, Colors, Effect, Facing, Grid, Rect, RubyEdit, Snapshot, Stamp, Story,
    Tool, Typed, Vec2, Wand,
};
use koharu_renderer::Gpu;
use koharu_scene::{Bounds, CharStyle, LayerId, PageId};
use tauri::{
    AppHandle, LogicalPosition, Manager as _, WebviewUrl,
    webview::{PageLoadEvent, WebviewBuilder},
};
use tauri_runtime_cef::{
    AsCefWebviewAttributes as _, CefRuntime, Offscreen, OffscreenView, WebviewBuilderCefExt as _,
    cef::{
        AcceleratedPaintInfo, Browser, BrowserHost, CefString, CursorType, ImplBrowser as _,
        ImplBrowserHost as _, ImplFrame as _, PaintElementType, sys::cef_cursor_type_t,
    },
};
use tokio::sync::oneshot;
use winit::{
    cursor::CursorIcon,
    dpi::{LogicalSize, PhysicalPosition, PhysicalSize},
    event::{Ime, WindowEvent},
    monitor::MonitorHandle,
    window::{ImeCapabilities, ImeEnableRequest, ImeRequest, ImeRequestData, Window},
};

use self::{
    compose::Compositor, glass::NativeGlassHost, input::Input, lockstep::Lockstep, pace::Pacer,
    paint::Painted, shared::Importer,
};
pub use self::{
    glass::{GlassAppearance, GlassRegion, GlassStyle, GlassTone, SystemGlass},
    hdr::DisplayHdrInfo,
    input::Pointer,
    keys::{Place, places},
    shared::sharing,
};
use crate::{app::App, events};

/// The window's label in `tauri.conf.json`, and its webview's.
pub const MAIN: &str = "main";

thread_local! {
    /// Every open editor window, keyed by its label, on the main thread from
    /// `open` until it's destroyed.
    static WINDOWS: RefCell<HashMap<String, Main>> = RefCell::default();
}

fn has_window(label: &str) -> bool {
    WINDOWS.with_borrow(|windows| windows.contains_key(label))
}

/// Runs `f` on window `label`, if this is the main thread and it's open.
fn with<T>(label: &str, f: impl FnOnce(&mut Main) -> T) -> Option<T> {
    WINDOWS.with_borrow_mut(|windows| windows.get_mut(label).map(f))
}

/// Runs `change` on window `label`, draws it again, and tells its interface
/// where the page and the selection show if either moved, once the borrow is
/// over.
fn change(label: &str, change: impl FnOnce(&mut Main)) {
    let moved = with(label, |main| {
        change(main);
        main.request_redraw();
        main.follow_typing();
        (
            main.handle.clone(),
            main.moved(),
            main.selection_moved(),
            main.scale_moved(),
            main.area_moved(),
            main.typing_moved(),
        )
    });
    let Some((handle, camera, selection, scale, area, typing)) = moved else {
        return;
    };
    if let Some(camera) = camera {
        events::CAMERA.tell_window(&handle, label, camera);
    }
    if let Some(bounds) = selection {
        events::SELECTION_BOUNDS.tell_window(&handle, label, bounds);
    }
    if let Some(scale) = scale {
        events::FIT_SCALE.tell_window(&handle, label, scale);
    }
    if let Some(bounds) = area {
        events::AREA.tell_window(&handle, label, bounds);
    }
    if let Some(typed) = typing {
        events::TYPING.tell_window(&handle, label, typed);
    }
}

/// An editor window as other threads reach it: each change runs on the main
/// thread, in the order asked, and draws again. Before the window opens, as
/// in tests, which open none, a change goes nowhere.
#[derive(Clone)]
pub struct Screen {
    label: String,
    handle: Arc<OnceLock<AppHandle<CefRuntime>>>,
}

impl Default for Screen {
    fn default() -> Self {
        Self::new(MAIN)
    }
}

impl Screen {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            handle: Arc::new(OnceLock::new()),
        }
    }

    fn change(&self, change: impl FnOnce(&mut Main) + Send + 'static) {
        let Some(handle) = self.handle.get() else {
            return;
        };
        let label = self.label.clone();
        if let Err(error) = handle.run_on_main_thread(move || self::change(&label, change)) {
            tracing::warn!("failed to change window {}: {error}", self.label);
        }
    }

    /// The open project's canvas, set up as the interface asked, or none.
    pub fn set_canvas(&self, canvas: Option<Canvas>) {
        self.change(move |main| main.set_canvas(canvas));
    }

    /// What the canvas shows, after a change, with the page facing it in a
    /// two-page spread.
    pub fn show(&self, snapshot: Snapshot, facing: Option<Facing>) {
        self.change(move |main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.show(snapshot);
                canvas.face(facing);
            }
        });
    }

    /// Shows the page without the one facing it, which takes no render.
    pub fn show_alone(&self) {
        self.change(|main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.face(None);
            }
        });
    }

    /// Moves the canvas to the element's rectangle, in CSS pixels, which the
    /// interface's next frame lays out; none while it lays out no canvas
    /// element.
    pub fn set_viewport(&self, element: Option<Rect>) {
        self.change(move |main| {
            let viewport = element.unwrap_or(Rect::ZERO);
            // The same place again, as a resize observer's first report,
            // brings no frame to wait for.
            if viewport == main.viewport {
                return;
            }
            main.viewport = viewport;
            main.place();
            main.lockstep.ask();
            // The page facing the shown one is the reader's, and goes with
            // its canvas element: the next element's layout then places the
            // page alone as soon as it's asked for.
            if element.is_none()
                && let Some(canvas) = &mut main.canvas
            {
                canvas.face(None);
            }
        });
    }

    /// Like `change`, for a change that answers canvas effects, which `app`
    /// carries out once the window is free again.
    fn answer(&self, app: Arc<App>, act: impl FnOnce(&mut Main) -> Vec<Effect> + Send + 'static) {
        let Some(handle) = self.handle.get() else {
            return;
        };
        let label = self.label.clone();
        let run = move || {
            let mut effects = Vec::new();
            change(&label, |main| effects = act(main));
            input::carry(&app, &label, effects);
        };
        if let Err(error) = handle.run_on_main_thread(run) {
            tracing::warn!("failed to change window {}: {error}", self.label);
        }
    }

    /// The interface's tool; another commits typing.
    pub fn set_tool(&self, app: Arc<App>, tool: Tool) {
        self.answer(app, move |main| {
            main.settings.tool = tool;
            main.canvas
                .as_mut()
                .map_or_else(Vec::new, |canvas| canvas.set_tool(tool))
        });
    }

    /// Commits typing, as leaving its page does, and returns once the commit
    /// is in the project.
    pub async fn finish_typing(&self, app: Arc<App>) {
        self.answer(app, |main| {
            main.canvas
                .as_mut()
                .map_or_else(Vec::new, Canvas::finish_typing)
        });
        // Changes run in the order asked, so this one runs after the commit.
        let (done, finished) = oneshot::channel();
        self.change(move |_| {
            let _ = done.send(());
        });
        let _ = finished.await;
    }

    /// Styles what's being typed, as the type bar asks: the selected
    /// characters, or the next ones typed at a caret.
    pub fn style_typing(&self, patch: CharStyle) {
        self.change(move |main| {
            if let Some(canvas) = &mut main.canvas
                && let Err(error) = canvas.style_typing(&patch)
            {
                tracing::error!("the canvas failed to style its typing: {error:#}");
            }
        });
    }

    /// What the type bar's ruby field does while typing.
    pub fn annotate_typing(&self, edit: RubyEdit) {
        self.change(move |main| {
            if let Some(canvas) = &mut main.canvas
                && let Err(error) = canvas.annotate_typing(&edit)
            {
                tracing::error!("the canvas failed to set ruby on its typing: {error:#}");
            }
        });
    }

    /// Types `text` into what's being typed, as a paste does.
    pub fn insert(&self, text: String) {
        self.change(move |main| {
            if let Some(canvas) = &mut main.canvas
                && let Err(error) = canvas.insert(&text)
            {
                tracing::error!("the canvas failed to paste: {error:#}");
            }
        });
    }

    pub fn set_brush(&self, brush: Brush) {
        self.change(move |main| {
            main.settings.brush = brush;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_brush(brush);
            }
        });
    }

    pub fn set_wand(&self, wand: Wand) {
        self.change(move |main| {
            main.settings.wand = wand;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_wand(wand);
            }
        });
    }

    pub fn set_stamp(&self, stamp: Stamp) {
        self.change(move |main| {
            main.settings.stamp = stamp;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_stamp(stamp);
            }
        });
    }

    pub fn set_colors(&self, colors: Colors) {
        self.change(move |main| {
            main.settings.colors = colors;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_colors(colors);
            }
        });
    }

    pub fn set_story(&self, story: Story) {
        self.change(move |main| {
            main.settings.story = story;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_story(story);
            }
        });
    }

    pub fn set_original(&self, original: bool) {
        self.change(move |main| {
            main.settings.original = original;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_original(original);
            }
        });
    }

    pub fn set_scroll_pages(&self, scroll_pages: bool) {
        self.change(move |main| {
            main.settings.scroll_pages = scroll_pages;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_scroll_pages(scroll_pages);
            }
        });
    }

    /// Scrolls the canvas by `delta` CSS pixels.
    pub fn scroll(&self, delta: Vec2) {
        self.change(move |main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.scroll_by(delta);
            }
        });
    }

    pub fn set_rulers(&self, rulers: bool) {
        self.change(move |main| {
            main.settings.rulers = rulers;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_rulers(rulers);
            }
        });
    }

    pub fn set_grid(&self, grid: Grid) {
        self.change(move |main| {
            main.settings.grid = grid;
            if let Some(canvas) = &mut main.canvas {
                canvas.set_grid(grid);
            }
        });
    }

    /// Fits the page in the canvas.
    pub fn fit(&self) {
        self.change(|main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.fit();
            }
        });
    }

    /// Fills the canvas's width from the top of the page.
    pub fn fit_width(&self) {
        self.change(|main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.fit_width();
            }
        });
    }

    /// Zooms about the canvas's centre, `zoom` CSS pixels to a page pixel.
    pub fn zoom_to(&self, zoom: f64) {
        self.change(move |main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.zoom_to(zoom);
            }
        });
    }

    /// Puts the view upright again.
    pub fn reset_turn(&self) {
        self.change(|main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.reset_turn();
            }
        });
    }

    /// The interface's selection; another layer commits typing.
    pub fn select(&self, app: Arc<App>, layers: Vec<LayerId>) {
        self.answer(app, move |main| {
            main.canvas
                .as_mut()
                .map_or_else(Vec::new, |canvas| canvas.select(layers))
        });
    }

    /// An arrow key's move of the selection.
    pub fn nudge(&self, app: Arc<App>, by: Vec2) {
        self.answer(app, move |main| {
            main.canvas
                .as_mut()
                .map_or_else(Vec::new, |canvas| canvas.nudge(by))
        });
    }

    /// The canvas's area, for a fill: its page, its bounds, and its coverage.
    pub fn area(&self) -> oneshot::Receiver<Option<(PageId, koharu_scene::Rect, Vec<u8>)>> {
        let (sender, receiver) = oneshot::channel();
        self.change(move |main| {
            // The command waiting for it may be gone.
            let _ = sender.send(main.canvas.as_ref().and_then(Canvas::area));
        });
        receiver
    }

    /// Drops the canvas's area.
    pub fn deselect(&self) {
        self.change(|main| {
            if let Some(canvas) = &mut main.canvas {
                canvas.deselect();
            }
        });
    }

    /// Shows or hides native window control buttons (macOS overlay traffic
    /// lights) so borderless reading leaves no chrome over the page.
    pub fn set_window_controls_visible(&self, visible: bool) {
        self.change(move |main| {
            main.controls_visible = visible;
            main.apply_window_controls_visible();
        });
    }

    /// Reads current OS Liquid Glass capabilities, public Accessibility display
    /// preferences, and this window's native outer corner radius on the main thread.
    pub async fn system_glass(&self) -> SystemGlass {
        let Some(handle) = self.handle.get().cloned() else {
            return glass::system_glass(None);
        };
        let label = self.label.clone();
        let (sender, receiver) = oneshot::channel();
        if handle
            .run_on_main_thread(move || {
                let info = with(&label, |main| {
                    let window = main.window();
                    let info = glass::system_glass(window.as_deref());
                    main.last_system_glass = Some(info);
                    info
                })
                .unwrap_or_else(|| glass::system_glass(None));
                let _ = sender.send(info);
            })
            .is_err()
        {
            return glass::system_glass(None);
        }
        receiver.await.unwrap_or_else(|_| glass::system_glass(None))
    }

    /// Configures native Liquid Glass style, OS window appearance, and backing tone.
    pub fn set_window_glass(
        &self,
        style: GlassStyle,
        appearance: GlassAppearance,
        tone: GlassTone,
    ) {
        let Some(handle) = self.handle.get().cloned() else {
            return;
        };
        let label = self.label.clone();
        if let Err(error) = handle.clone().run_on_main_thread(move || {
            let appearance_change = with(&label, |main| {
                main.glass_style = style;
                main.glass_tone = tone;
                if let Some(window) = main.window() {
                    main.glass
                        .sync(window.as_ref(), style, tone, &main.glass_regions);
                }
                let changed = main.glass_appearance != appearance;
                main.glass_appearance = appearance;
                main.request_redraw();
                changed.then_some((appearance, main.controls_visible))
            })
            .flatten();
            // Run `set_theme` outside the `WINDOWS` borrow: it calls into CEF
            // and AppKit, which can re-enter window callbacks.
            if let Some((next_appearance, controls_visible)) = appearance_change
                && let Some(tauri_window) = handle.get_window(&label)
            {
                let theme = match next_appearance {
                    GlassAppearance::System => None,
                    GlassAppearance::Light => Some(tauri::Theme::Light),
                    GlassAppearance::Dark => Some(tauri::Theme::Dark),
                };
                let _ = tauri_window.set_theme(theme);
                if !controls_visible {
                    let reapply = label.clone();
                    let _ = handle.run_on_main_thread(move || {
                        with(&reapply, |main| main.apply_window_controls_visible());
                    });
                }
            }
        }) {
            tracing::warn!(
                "failed to configure window glass for {}: {error}",
                self.label
            );
        }
    }

    /// Sets the native `NSGlassEffectView` regions over the window, in CSS pixels (DIPs).
    pub fn set_glass_regions(&self, regions: Vec<GlassRegion>) {
        self.change(move |main| {
            if main.glass_regions != regions {
                main.glass_regions = regions;
                if let Some(window) = main.window() {
                    main.glass.sync(
                        window.as_ref(),
                        main.glass_style,
                        main.glass_tone,
                        &main.glass_regions,
                    );
                }
            }
        });
    }

    /// Reads current display HDR / Dolby Vision / EDR capabilities and active state.
    pub async fn display_hdr(&self) -> DisplayHdrInfo {
        let Some(handle) = self.handle.get().cloned() else {
            return hdr::detect(None, false, false);
        };
        let label = self.label.clone();
        let (sender, receiver) = oneshot::channel();
        if handle
            .run_on_main_thread(move || {
                let info = with(&label, |main| {
                    let info = main.current_display_hdr();
                    main.hdr_supported = info.hdr_supported;
                    main.last_display_hdr = Some(info);
                    info
                })
                .unwrap_or_else(|| hdr::detect(None, false, false));
                let _ = sender.send(info);
            })
            .is_err()
        {
            return hdr::detect(None, false, false);
        }
        receiver
            .await
            .unwrap_or_else(|_| hdr::detect(None, false, false))
    }

    /// Enables or disables HDR / Dolby Vision (EDR) compositing live for this window.
    pub async fn set_hdr_enabled(&self, enabled: bool) -> DisplayHdrInfo {
        let Some(handle) = self.handle.get().cloned() else {
            return hdr::detect(None, enabled, false);
        };
        let label = self.label.clone();
        let emit_handle = handle.clone();
        let emit_label = self.label.clone();
        let (sender, receiver) = oneshot::channel();
        if handle
            .run_on_main_thread(move || {
                let info = with(&label, |main| {
                    main.hdr_enabled = enabled;
                    let info = main.current_display_hdr();
                    main.hdr_supported = info.hdr_supported;
                    main.last_display_hdr = Some(info);
                    main.request_redraw();
                    info
                })
                .unwrap_or_else(|| hdr::detect(None, enabled, false));
                events::DISPLAY_HDR.tell_window(&emit_handle, &emit_label, info);
                let _ = sender.send(info);
            })
            .is_err()
        {
            return hdr::detect(None, enabled, false);
        }
        receiver
            .await
            .unwrap_or_else(|_| hdr::detect(None, enabled, false))
    }

    /// The window as its next composited frame shows it: the canvas and
    /// CEF's paint together.
    pub fn capture(&self) -> oneshot::Receiver<RgbaImage> {
        let (sender, receiver) = oneshot::channel();
        self.change(move |main| main.captures.push(sender));
        receiver
    }
}

/// An editor window as the main thread holds it.
struct Main {
    /// Window and child webview label.
    label: String,
    /// The GPU the surface and CEF's frames are on.
    gpu: Arc<Gpu>,
    /// Tells the interface where the page shows.
    handle: AppHandle<CefRuntime>,
    /// The webview's layout, which the runtime keeps current; set when CEF
    /// creates the browser.
    view: Option<OffscreenView>,
    painted: Painted,
    /// Captures waiting for the next composited frame.
    captures: Vec<oneshot::Sender<RgbaImage>>,
    /// The open project's canvas.
    canvas: Option<Canvas>,
    /// The canvas element's rectangle, in CSS pixels.
    viewport: Rect,
    /// Keeps the canvas in step with the interface's frames.
    lockstep: Lockstep,
    /// What the interface set, for a canvas made later.
    settings: Settings,
    /// The camera as the interface last heard it.
    camera: Option<Camera>,
    /// Where the selection lies on the page, as the interface last heard it.
    selection: Option<Bounds>,
    /// The scale fitting draws the selection's text at, as the interface last
    /// heard it.
    scale: Option<f64>,
    /// Where the canvas's area lies on the page, as the interface last heard
    /// it.
    area: Option<Bounds>,
    /// What's being typed, as the interface last heard it.
    typed: Option<Typed>,
    /// The typing caret where the input method's candidate window was last
    /// placed, in the window's physical pixels.
    caret: Option<Rect>,
    /// Redraws the canvas while it types, for its caret's blink.
    blink: Option<tauri::async_runtime::JoinHandle<()>>,
    /// The browser CEF first paints for, which input reaches through its
    /// host.
    browser: Option<Browser>,
    /// The identifier of the browser `copy_frames` closes, which can still
    /// paint until CEF has closed it.
    closing: Option<i32>,
    input: Input,
    /// CEF's cursor, put back when the pointer leaves the canvas; `None`
    /// hides it.
    web_cursor: Option<CursorIcon>,
    compositor: Option<Compositor>,
    /// Whether the input method composes for the page yet.
    ime: bool,
    /// Takes CEF's frames and paces them, where it shares them as GPU
    /// textures.
    shared: Option<Shared>,
    /// The monitor the window was last on.
    monitor: Option<MonitorHandle>,
    /// The frames a second CEF renders the page at, and the pacer paces
    /// by: that monitor's refresh rate.
    frame_rate: i32,
    /// Liquid Glass style for native macOS `NSGlassEffectView` surfaces.
    glass_style: GlassStyle,
    /// Last synced OS window appearance for traffic lights and native glass.
    glass_appearance: GlassAppearance,
    /// Visual tone for the opaque window backing layer beneath native glass.
    glass_tone: GlassTone,
    /// Native Liquid Glass regions over the window, in CSS pixels (DIPs).
    glass_regions: Vec<GlassRegion>,
    /// Native AppKit `NSGlassEffectContainerView` + Layer 2 UI overlay host on macOS.
    glass: NativeGlassHost,
    /// Last reported `SystemGlass` snapshot for this window (to emit live updates on change).
    last_system_glass: Option<SystemGlass>,
    /// Whether HDR / Dolby Vision (EDR) output is enabled for this window.
    /// Defaults to `false` to match Koharu's sRGB rendering docs and Apple's
    /// official EDR power guidelines; opt-in via Settings -> Appearance.
    hdr_enabled: bool,
    /// Cached display HDR capability refreshed on screen/monitor/toggle changes
    /// so `present()` never invokes ObjC `NSScreen`/`AVPlayer` queries per frame.
    hdr_supported: bool,
    /// Last reported `DisplayHdrInfo` snapshot for this window.
    last_display_hdr: Option<DisplayHdrInfo>,
    /// Whether this window is currently hidden/occluded (`WindowEvent::Occluded`).
    occluded: bool,
    /// Whether native traffic lights should remain visible.
    controls_visible: bool,
}

struct Shared {
    importer: Importer,
    pacer: Pacer,
}

impl Shared {
    fn new(gpu: &Gpu) -> Self {
        Self {
            importer: Importer::new(gpu),
            pacer: Pacer::new(),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Settings {
    tool: Tool,
    brush: Brush,
    wand: Wand,
    stamp: Stamp,
    colors: Colors,
    story: Story,
    original: bool,
    scroll_pages: bool,
    rulers: bool,
    grid: Grid,
}

impl Main {
    fn request_redraw(&self) {
        if let Some(view) = &self.view {
            view.request_redraw();
        }
    }

    fn window(&self) -> Option<Arc<dyn Window>> {
        self.view.as_ref().and_then(OffscreenView::window)
    }

    /// Physical pixels to a device-independent one.
    fn scale(&self) -> f64 {
        self.window().map_or(1.0, |window| window.scale_factor())
    }

    /// The canvas's place in the window, in whole physical pixels.
    fn physical_viewport(&self) -> Rect {
        let (scale, viewport) = (self.scale(), self.viewport);
        Rect::new(
            (viewport.x0 * scale).round(),
            (viewport.y0 * scale).round(),
            (viewport.x1 * scale).round(),
            (viewport.y1 * scale).round(),
        )
    }

    fn set_canvas(&mut self, canvas: Option<Canvas>) {
        // Typing commits into the canvas's own project, which may have closed.
        // The same project shown again has lost its pages, and the text too.
        if let Some(old) = &mut self.canvas
            && canvas
                .as_ref()
                .is_none_or(|new| !Arc::ptr_eq(new.session(), old.session()))
        {
            for effect in old.finish_typing() {
                if let Effect::Edit(edit) = effect
                    && let Err(error) = old.session().lock().apply(edit)
                {
                    tracing::error!("failed to commit the canvas's typing: {error:#}");
                }
            }
        }
        let (viewport, scale, settings) = (self.physical_viewport(), self.scale(), self.settings);
        self.canvas = canvas.map(|mut canvas| {
            canvas.set_viewport(viewport, scale);
            canvas.set_tool(settings.tool);
            canvas.set_brush(settings.brush);
            canvas.set_wand(settings.wand);
            canvas.set_stamp(settings.stamp);
            canvas.set_colors(settings.colors);
            canvas.set_story(settings.story);
            canvas.set_original(settings.original);
            canvas.set_scroll_pages(settings.scroll_pages);
            canvas.set_rulers(settings.rulers);
            canvas.set_grid(settings.grid);
            canvas
        });
    }

    /// Places the canvas in the window again, for its viewport and scale.
    fn place(&mut self) {
        let (viewport, scale) = (self.physical_viewport(), self.scale());
        if let Some(canvas) = &mut self.canvas {
            canvas.set_viewport(viewport, scale);
        }
    }

    /// The camera, if it moved since the interface last heard it. While the
    /// canvas places no page, as with no canvas element, there's none, and
    /// the next is told afresh: the interface forgets the camera with its
    /// canvas element.
    fn moved(&mut self) -> Option<Camera> {
        let Some(camera) = self.canvas.as_ref().and_then(Canvas::placement) else {
            self.camera = None;
            return None;
        };
        (self.camera != Some(camera)).then(|| {
            self.camera = Some(camera);
            camera
        })
    }

    /// Where the selection lies on the page, if that moved since the
    /// interface last heard it.
    fn selection_moved(&mut self) -> Option<Option<Bounds>> {
        let bounds = self
            .canvas
            .as_ref()
            .and_then(Canvas::selection_bounds)
            .map(bounds);
        (self.selection != bounds).then(|| {
            self.selection = bounds;
            bounds
        })
    }

    /// The scale fitting draws the selection's text at, if that changed since
    /// the interface last heard it.
    fn scale_moved(&mut self) -> Option<Option<f64>> {
        let scale = self.canvas.as_ref().and_then(Canvas::fit_scale);
        (self.scale != scale).then(|| {
            self.scale = scale;
            scale
        })
    }

    /// Where the canvas's area lies on the page, if that moved since the
    /// interface last heard it.
    fn area_moved(&mut self) -> Option<Option<Bounds>> {
        let area = self
            .canvas
            .as_ref()
            .and_then(Canvas::area_bounds)
            .map(bounds);
        (self.area != area).then(|| {
            self.area = area;
            area
        })
    }

    /// What's being typed, if that changed since the interface last heard
    /// it.
    fn typing_moved(&mut self) -> Option<Option<Typed>> {
        let typed = self.canvas.as_ref().and_then(Canvas::typing);
        (self.typed != typed).then(|| {
            self.typed = typed.clone();
            typed
        })
    }

    /// While the canvas types, places the input method's candidate window at
    /// its caret, as an editor does, and keeps the caret blinking.
    fn follow_typing(&mut self) {
        let caret = self.canvas.as_ref().and_then(Canvas::caret_area);
        if caret != self.caret {
            self.caret = caret;
            if let (Some(caret), Some(window)) = (caret, self.window()) {
                let area = ImeRequestData::default().with_cursor_area(
                    PhysicalPosition::new(caret.x0, caret.y0).into(),
                    PhysicalSize::new(caret.width().max(1.0), caret.height().max(1.0)).into(),
                );
                let _ = window.request_ime_update(ImeRequest::Update(area));
            }
        }
        match (caret.is_some(), &self.blink) {
            (true, None) => self.blink = Some(blink(self.handle.clone(), self.label.clone())),
            (false, Some(_)) => {
                if let Some(blink) = self.blink.take() {
                    blink.abort();
                }
            }
            _ => {}
        }
    }

    fn host(&self) -> Option<BrowserHost> {
        self.browser.as_ref().and_then(|browser| browser.host())
    }

    /// Takes a frame CEF shared: the page's, or the popup's. The transparency
    /// mask is read back lazily in `ensure_mask` only when pointer hit-testing
    /// actually queries over the canvas viewport, avoiding main-thread Metal
    /// readback stalls during background repaints.
    fn take_shared(&mut self, type_: PaintElementType, info: &AcceleratedPaintInfo) -> Result<()> {
        // Hidden/occluded windows pause CEF via `was_hidden(1)`; drop any
        // late in-flight frames so they never stall the main thread on
        // `wgpu::Device::poll(Wait)`.
        if self.occluded {
            return Ok(());
        }
        // On a lost GPU, frames wait for the window to move to a new one.
        let Some(shared) = self.shared.as_mut().filter(|_| !self.gpu.lost()) else {
            return Ok(());
        };
        let frame = shared.importer.take(&self.gpu, info)?;
        if type_ == PaintElementType::POPUP {
            self.painted.popup_frame = Some(frame);
            self.painted.popup_seq += 1;
            return Ok(());
        }
        let number = self.lockstep.arrive();
        if let Some(view) = &self.view {
            shared
                .pacer
                .arrive(frame, number, info.extra.timestamp, self.frame_rate, view);
        }
        Ok(())
    }

    /// Reads back the displayed shared frame's transparency mask if it is out
    /// of date. Called lazily only when pointer routing actually inspects a
    /// point inside the canvas viewport.
    fn ensure_mask(&mut self) {
        if self.painted.mask_frame == self.painted.frame || self.gpu.lost() {
            return;
        }
        let (Some(shared), Some(frame)) = (&mut self.shared, &self.painted.view_frame) else {
            return;
        };
        match shared.importer.mask(&self.gpu, frame) {
            Ok(mask) => {
                self.painted.mask = Some(mask);
                self.painted.mask_frame = self.painted.frame;
            }
            Err(error) => {
                tracing::warn!("failed to read shared frame transparency mask: {error:#}");
            }
        }
    }

    /// Follows the window to the monitor it's on now, rendering at that
    /// monitor's refresh rate; the new frame rate, if it changed.
    fn follow_monitor(&mut self) -> Option<i32> {
        let monitor = self.window()?.current_monitor();
        if monitor == self.monitor {
            return None;
        }
        let frame_rate = refresh::frame_rate(monitor.as_ref());
        self.monitor = monitor;
        (frame_rate != self.frame_rate).then(|| {
            self.frame_rate = frame_rate;
            frame_rate
        })
    }

    /// CEF's cursor, over its page.
    fn set_web_cursor(&mut self, cursor: CursorType) {
        self.web_cursor = icon(cursor);
        if self.input.over_web()
            && let Some(window) = self.window()
        {
            set_cursor(window.as_ref(), self.web_cursor);
        }
    }

    fn current_display_hdr(&self) -> DisplayHdrInfo {
        let window = self.window();
        let supports_surface = self
            .compositor
            .as_ref()
            .map_or(true, Compositor::supports_hdr);
        let active = self
            .compositor
            .as_ref()
            .map_or(self.hdr_enabled && supports_surface, |c| {
                c.hdr_active() || (self.hdr_enabled && c.supports_hdr())
            });
        hdr::detect(window.as_deref(), self.hdr_enabled, active)
    }

    fn apply_window_controls_visible(&self) {
        #[cfg(target_os = "macos")]
        {
            use objc2_app_kit::{NSView, NSWindowButton};
            use wgpu::rwh::{HasWindowHandle as _, RawWindowHandle};

            let visible = self.controls_visible;
            if let Some(window) = self.window()
                && let Ok(handle) = window.window_handle()
                && let RawWindowHandle::AppKit(appkit) = handle.as_raw()
            {
                // SAFETY: runs on the main thread while `window` is alive.
                unsafe {
                    let view = &*(appkit.ns_view.as_ptr() as *const NSView);
                    if let Some(ns_window) = view.window() {
                        for kind in [
                            NSWindowButton::CloseButton,
                            NSWindowButton::MiniaturizeButton,
                            NSWindowButton::ZoomButton,
                        ] {
                            if let Some(button) = ns_window.standardWindowButton(kind) {
                                button.setHidden(!visible);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Composites the canvas and CEF's paint on the window, and answers the
    /// waiting captures with the same frame.
    fn present(&mut self, window: &Arc<dyn Window>) {
        if self.occluded && self.captures.is_empty() {
            return;
        }
        let size = window.surface_size();
        // A minimized window has no surface to draw on; the restore's
        // resize draws again.
        if size.width == 0 || size.height == 0 {
            return;
        }
        let native_glass = self.glass.sync(
            window.as_ref(),
            self.glass_style,
            self.glass_tone,
            &self.glass_regions,
        );
        // What the window made on a lost GPU goes with it, to be made again
        // on the process's new one: the surface below, and CEF's frames,
        // which CEF paints again after this call returns.
        if self.gpu.lost() {
            self.gpu = match Gpu::get() {
                Ok(gpu) => gpu,
                Err(error) => {
                    tracing::error!("failed to present the window: {error:#}");
                    return;
                }
            };
            self.compositor = None;
            self.painted.view_frame = None;
            self.painted.popup_frame = None;
            self.painted.mask = None;
            self.painted.mask_frame = 0;
            self.lockstep.lose();
            if let Some(shared) = &mut self.shared {
                *shared = Shared::new(&self.gpu);
            }
            if let Some(host) = self.host() {
                host.invalidate(PaintElementType::VIEW);
                host.invalidate(PaintElementType::POPUP);
            }
        }
        if let (Some(shared), Some(view)) = (&mut self.shared, &self.view) {
            let now = Instant::now();
            shared
                .pacer
                .show(&mut self.painted, now, self.lockstep.holds(), view);
        }
        self.lockstep.settle(self.painted.frame);
        if self.compositor.is_none() {
            match Compositor::new(&self.gpu, Arc::clone(window)) {
                Ok(created) => self.compositor = Some(created),
                Err(error) => {
                    tracing::error!("failed to create the window's surface: {error:#}");
                    return;
                }
            }
        }
        let viewport = self.physical_viewport();
        let Some(compositor) = self.compositor.as_mut() else {
            return;
        };
        if native_glass
            && let Some(overlay_handle) = self.glass.overlay_handle()
            && let Err(error) = compositor.ensure_overlay(&self.gpu, overlay_handle)
        {
            tracing::error!("failed to create the Liquid Glass UI overlay surface: {error:#}");
        }
        let (canvas, canvas_revision) = self.lockstep.picture(self.canvas.as_mut(), viewport);
        if self.last_display_hdr.is_none() {
            let detected = hdr::detect(
                Some(window.as_ref()),
                self.hdr_enabled,
                self.hdr_enabled && compositor.supports_hdr(),
            );
            self.hdr_supported = detected.hdr_supported;
            self.last_display_hdr = Some(detected);
        }
        let want_hdr = self.hdr_enabled && self.hdr_supported;
        let prev_hdr_active = compositor.hdr_active();
        if let Err(error) = compositor.present(
            &self.gpu,
            window.as_ref(),
            (size.width, size.height),
            native_glass,
            want_hdr,
            self.glass_tone,
            &mut self.painted,
            canvas,
            canvas_revision,
            std::mem::take(&mut self.captures),
        ) {
            tracing::error!("failed to present the window: {error:#}");
            // The next frame makes the surface again, and draws what
            // `painted` still holds on it, as after a lost GPU.
            self.compositor = None;
        } else if compositor.hdr_active() != prev_hdr_active {
            let live_hdr = hdr::detect(
                Some(window.as_ref()),
                self.hdr_enabled,
                compositor.hdr_active(),
            );
            self.hdr_supported = live_hdr.hdr_supported;
            self.last_display_hdr = Some(live_hdr);
            events::DISPLAY_HDR.tell_window(&self.handle, &self.label, live_hdr);
        }
    }
}

/// The winit cursor of CEF's.
fn icon(cursor: CursorType) -> Option<CursorIcon> {
    match cursor.as_ref() {
        cef_cursor_type_t::CT_NONE => None,
        cef_cursor_type_t::CT_CROSS => Some(CursorIcon::Crosshair),
        cef_cursor_type_t::CT_HAND => Some(CursorIcon::Pointer),
        cef_cursor_type_t::CT_IBEAM => Some(CursorIcon::Text),
        cef_cursor_type_t::CT_VERTICALTEXT => Some(CursorIcon::VerticalText),
        cef_cursor_type_t::CT_WAIT => Some(CursorIcon::Wait),
        cef_cursor_type_t::CT_PROGRESS => Some(CursorIcon::Progress),
        cef_cursor_type_t::CT_HELP => Some(CursorIcon::Help),
        cef_cursor_type_t::CT_EASTRESIZE => Some(CursorIcon::EResize),
        cef_cursor_type_t::CT_NORTHRESIZE => Some(CursorIcon::NResize),
        cef_cursor_type_t::CT_NORTHEASTRESIZE => Some(CursorIcon::NeResize),
        cef_cursor_type_t::CT_NORTHWESTRESIZE => Some(CursorIcon::NwResize),
        cef_cursor_type_t::CT_SOUTHRESIZE => Some(CursorIcon::SResize),
        cef_cursor_type_t::CT_SOUTHEASTRESIZE => Some(CursorIcon::SeResize),
        cef_cursor_type_t::CT_SOUTHWESTRESIZE => Some(CursorIcon::SwResize),
        cef_cursor_type_t::CT_WESTRESIZE => Some(CursorIcon::WResize),
        cef_cursor_type_t::CT_NORTHSOUTHRESIZE => Some(CursorIcon::NsResize),
        cef_cursor_type_t::CT_EASTWESTRESIZE => Some(CursorIcon::EwResize),
        cef_cursor_type_t::CT_NORTHEASTSOUTHWESTRESIZE => Some(CursorIcon::NeswResize),
        cef_cursor_type_t::CT_NORTHWESTSOUTHEASTRESIZE => Some(CursorIcon::NwseResize),
        cef_cursor_type_t::CT_COLUMNRESIZE => Some(CursorIcon::ColResize),
        cef_cursor_type_t::CT_ROWRESIZE => Some(CursorIcon::RowResize),
        cef_cursor_type_t::CT_MIDDLEPANNING
        | cef_cursor_type_t::CT_EASTPANNING
        | cef_cursor_type_t::CT_NORTHPANNING
        | cef_cursor_type_t::CT_NORTHEASTPANNING
        | cef_cursor_type_t::CT_NORTHWESTPANNING
        | cef_cursor_type_t::CT_SOUTHPANNING
        | cef_cursor_type_t::CT_SOUTHEASTPANNING
        | cef_cursor_type_t::CT_SOUTHWESTPANNING
        | cef_cursor_type_t::CT_WESTPANNING
        | cef_cursor_type_t::CT_MOVE => Some(CursorIcon::Move),
        cef_cursor_type_t::CT_CELL => Some(CursorIcon::Cell),
        cef_cursor_type_t::CT_CONTEXTMENU => Some(CursorIcon::ContextMenu),
        cef_cursor_type_t::CT_ALIAS => Some(CursorIcon::Alias),
        cef_cursor_type_t::CT_NODROP | cef_cursor_type_t::CT_NOTALLOWED => {
            Some(CursorIcon::NotAllowed)
        }
        cef_cursor_type_t::CT_COPY => Some(CursorIcon::Copy),
        cef_cursor_type_t::CT_ZOOMIN => Some(CursorIcon::ZoomIn),
        cef_cursor_type_t::CT_ZOOMOUT => Some(CursorIcon::ZoomOut),
        cef_cursor_type_t::CT_GRAB => Some(CursorIcon::Grab),
        cef_cursor_type_t::CT_GRABBING => Some(CursorIcon::Grabbing),
        _ => Some(CursorIcon::Default),
    }
}

/// Shows `cursor`, or hides the pointer for `None`.
fn set_cursor(window: &dyn Window, cursor: Option<CursorIcon>) {
    match cursor {
        Some(icon) => {
            window.set_cursor_visible(true);
            window.set_cursor(icon.into());
        }
        None => window.set_cursor_visible(false),
    }
}

/// Keeps the browser the render handler is first called with, but not one
/// that's closing, which would take the input meant for the next.
fn remember(label: &str, browser: Option<&mut Browser>) {
    if let Some(browser) = browser {
        let identifier = browser.identifier();
        with(label, |main| {
            if main.closing != Some(identifier) {
                main.browser.get_or_insert_with(|| browser.clone());
            }
        });
    }
}

/// Renders the page at the refresh rate of the monitor the window moved to.
fn follow_monitor(label: &str) {
    let moved = with(label, |main| main.follow_monitor().zip(main.host())).flatten();
    if let Some((frame_rate, host)) = moved {
        host.set_windowless_frame_rate(frame_rate);
    }
}

/// Gives the page that just started the window's focus.
fn focus_page(label: &str) {
    let host = with(label, |main| {
        let focused = main.window().is_some_and(|window| window.has_focus());
        focused.then(|| main.host()).flatten()
    })
    .flatten();
    if let Some(host) = host {
        host.set_focus(1);
    }
}

/// Takes the keyboard focus from the page's focused field and notifies open
/// popovers/menus of an outside press, as a click on the canvas would in a
/// browser.
fn blur(label: &str) {
    let frame = with(label, |main| {
        main.browser
            .as_ref()
            .and_then(|browser| browser.main_frame())
    });
    if let Some(frame) = frame.flatten() {
        frame.execute_java_script(
            Some(&CefString::from(
                "(() => {\
                    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();\
                    const init = { bubbles: true, cancelable: true, button: 0, detail: 1, pointerType: 'mouse' };\
                    const target = document.documentElement;\
                    target.dispatchEvent(new PointerEvent('pointerdown', init));\
                    target.dispatchEvent(new MouseEvent('mousedown', init));\
                    target.dispatchEvent(new PointerEvent('pointerup', init));\
                    target.dispatchEvent(new MouseEvent('mouseup', init));\
                    target.dispatchEvent(new MouseEvent('click', init));\
                    window.dispatchEvent(new CustomEvent('koharu:dismiss-popups'));\
                })()",
            )),
            None,
            0,
        );
    }
}

/// Lets the input method compose text for the page.
fn enable_ime(label: &str, window: &dyn Window) {
    if with(label, |main| std::mem::replace(&mut main.ime, true)) != Some(false) {
        return;
    }
    let first = ImeRequestData::default().with_cursor_area(
        LogicalPosition::new(0, 0).into(),
        LogicalSize::new(1, 1).into(),
    );
    let request = ImeEnableRequest::new(ImeCapabilities::new().with_cursor_area(), first)
        .expect("the request carries the cursor area it asks for");
    if let Err(error) = window.request_ime_update(ImeRequest::Enable(request)) {
        tracing::warn!("the window has no input method: {error}");
    }
}

/// How often the canvas redraws while it types: twice a caret blink, so it
/// turns on time.
const BLINK: Duration = Duration::from_millis(265);

/// Redraws window `label` every `BLINK`, for the typing caret's blink.
fn blink(handle: AppHandle<CefRuntime>, label: String) -> tauri::async_runtime::JoinHandle<()> {
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(BLINK).await;
            let target = label.clone();
            let redraw = move || {
                with(&target, |main| main.request_redraw());
            };
            if handle.run_on_main_thread(redraw).is_err() {
                break;
            }
        }
    })
}

/// Opens an editor window from the main window's configuration, with one
/// webview covering it that renders off-screen into it, as GPU textures when
/// `shared`, and makes `screen` reach it. Must run on the main thread.
pub fn open(
    handle: &AppHandle<CefRuntime>,
    screen: &Screen,
    gpu: Arc<Gpu>,
    shared: bool,
) -> Result<()> {
    let label = screen.label.clone();
    let frames = shared.then(|| Shared::new(&gpu));
    WINDOWS.with_borrow_mut(|windows| {
        windows.insert(
            label.clone(),
            Main {
                label: label.clone(),
                gpu,
                handle: handle.clone(),
                view: None,
                painted: Painted::default(),
                captures: Vec::new(),
                canvas: None,
                viewport: Rect::ZERO,
                lockstep: Lockstep::default(),
                settings: Settings::default(),
                camera: None,
                selection: None,
                scale: None,
                area: None,
                typed: None,
                caret: None,
                blink: None,
                browser: None,
                closing: None,
                input: Input::default(),
                web_cursor: Some(CursorIcon::Default),
                compositor: None,
                ime: false,
                shared: frames,
                monitor: None,
                frame_rate: refresh::FALLBACK,
                glass_style: GlassStyle::Regular,
                glass_appearance: GlassAppearance::System,
                glass_tone: GlassTone::Light,
                glass_regions: Vec::new(),
                glass: NativeGlassHost::default(),
                last_system_glass: None,
                hdr_enabled: false,
                hdr_supported: false,
                last_display_hdr: None,
                occluded: false,
                controls_visible: true,
            },
        );
    });
    let _ = screen.handle.set(handle.clone());

    let mut config = handle
        .config()
        .app
        .windows
        .iter()
        .find(|window| window.label == MAIN)
        .context("the main window's configuration is missing")?
        .clone();
    config.label = label.clone();
    let build = (|| -> Result<tauri::Window<CefRuntime>> {
        let window = tauri::window::WindowBuilder::from_config(handle, &config)?
            .build()
            .with_context(|| format!("failed to create window {label}"))?;
        add_webview(&window, &label, config.url.clone(), shared)?;
        Ok(window)
    })();
    let window = match build {
        Ok(window) => window,
        Err(error) => {
            WINDOWS.with_borrow_mut(|windows| windows.remove(&label));
            return Err(error);
        }
    };
    #[cfg(target_os = "macos")]
    {
        static CHORDS: Once = Once::new();
        CHORDS.call_once(keys::take_edit_chords);
        static ACCESSIBILITY: Once = Once::new();
        ACCESSIBILITY.call_once(|| {
            glass::observe_accessibility(broadcast_system_glass);
            hdr::observe_display_changes(broadcast_display_hdr);
        });
    }
    window.show()?;
    window.set_focus()?;
    Ok(())
}

/// Adds the editor webview `label` to `window`, covering it and rendering
/// off-screen into it, as GPU textures when `shared`.
fn add_webview(
    window: &tauri::Window<CefRuntime>,
    label: &str,
    url: WebviewUrl,
    shared: bool,
) -> Result<()> {
    let paint_label = label.to_owned();
    let mut offscreen = Offscreen::new(move |view| {
        with(&paint_label, |main| main.view = Some(view.clone()));
        paint::Painter::new(paint_label.clone(), view)
    });
    // Without a native view, Chromium has nowhere to set the cursor itself.
    let cursor_label = label.to_owned();
    offscreen.cursor_handler = Some(Arc::new(move |cursor, _| {
        with(&cursor_label, |main| main.set_web_cursor(cursor));
    }));
    offscreen.shared_texture_enabled = shared;

    let size = window
        .inner_size()?
        .to_logical::<f64>(window.scale_factor()?);
    let focus_label = label.to_owned();
    let fps_label = label.to_owned();
    let mut webview = WebviewBuilder::<CefRuntime>::new(label, url)
        .auto_resize()
        .position(LogicalPosition::new(0.0, 0.0))
        .size(size)
        .transparent(true)
        .devtools(false)
        // The interface is the app's window, not a browser tab, so it applies no
        // browser zoom. Chromium zooms on any Ctrl+wheel the page doesn't cancel,
        // and CEF offers no way to turn that off, so the page cancels each one
        // from before its own scripts run. Its Ctrl+wheel handlers still get them.
        .initialization_script(indoc! {"
            addEventListener('wheel', (event) => {
              if (event.ctrlKey) event.preventDefault()
            }, { capture: true, passive: false })
        "})
        .on_page_load(move |webview, payload| match payload.event() {
            PageLoadEvent::Started => focus_page(&focus_label),
            // The canvas places itself by the page's CSS pixels at the window's
            // scale, so a zoom Chromium kept in the profile would shrink it.
            PageLoadEvent::Finished => {
                let _ = webview.set_zoom(1.0);
            }
        })
        .with_browser_settings(move |settings| {
            settings.windowless_frame_rate = with(&fps_label, |main| {
                main.follow_monitor();
                main.frame_rate
            })
            .unwrap_or(refresh::FALLBACK);
        });
    webview
        .runtime_specific_attributes_mut()
        .as_cef_webview_attributes_mut()
        .context("the webview isn't on the CEF runtime")?
        .offscreen = Some(offscreen);
    window
        .add_child(webview)
        .with_context(|| format!("failed to add webview {label}"))?;
    Ok(())
}

/// Puts window `label`'s webview back with CEF painting into memory, after a
/// frame it shared couldn't be imported.
fn copy_frames(label: &str) {
    let handle = with(label, |main| {
        main.shared.take()?;
        main.painted = Painted::default();
        main.closing = main.browser.take().map(|browser| browser.identifier());
        Some(main.handle.clone())
    })
    .flatten();
    let Some(handle) = handle else { return };
    let label = label.to_owned();
    thread::spawn(move || {
        if let Some(webview) = handle.get_webview(&label)
            && let Err(error) = webview.close()
        {
            tracing::error!("failed to close webview {label}: {error}");
            return;
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while handle.get_webview(&label).is_some() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        let reopen = handle.clone();
        let reopen_label = label.clone();
        let ran = handle.run_on_main_thread(move || {
            let added = reopen
                .get_window(&reopen_label)
                .with_context(|| format!("window {reopen_label} is gone"))
                .and_then(|window| {
                    let url = reopen
                        .config()
                        .app
                        .windows
                        .iter()
                        .find(|window| window.label == MAIN)
                        .context("the main window's configuration is missing")?
                        .url
                        .clone();
                    add_webview(&window, &reopen_label, url, false)
                });
            if let Err(error) = added {
                tracing::error!("failed to add webview {reopen_label} again: {error:#}");
            }
        });
        if let Err(error) = ran {
            tracing::error!("failed to add webview {label} again: {error}");
        }
    });
}

/// Routes `pointer` as window `label` would have, for the debug build's `debug_pointer`.
#[cfg(debug_assertions)]
pub fn feed(app: &Arc<App>, label: &str, pointer: Pointer, ctrl: bool, alt: bool, shift: bool) {
    let Some(window) = with(label, |main| main.window()).flatten() else {
        return;
    };
    let mut modifiers = winit::keyboard::ModifiersState::empty();
    modifiers.set(winit::keyboard::ModifiersState::CONTROL, ctrl);
    modifiers.set(winit::keyboard::ModifiersState::ALT, alt);
    modifiers.set(winit::keyboard::ModifiersState::SHIFT, shift);
    let Some(held) = with(label, |main| {
        std::mem::replace(&mut main.input.modifiers, modifiers)
    }) else {
        return;
    };
    input::pointer(app, label, window.as_ref(), pointer);
    with(label, |main| main.input.modifiers = held);
}

/// The native events of every window, from `Cef::on_window_event`.
pub fn on_window_event(app: &Arc<App>, label: &str, window: Arc<dyn Window>, event: &WindowEvent) {
    if !has_window(label) {
        return;
    }
    match event {
        WindowEvent::Destroyed => {
            with(label, |main| {
                // Drop Compositor first so the Layer 2 overlay `wgpu::Surface`
                // releases its `CAMetalLayer` before `NativeGlassHost` removes its NSView.
                main.compositor = None;
                main.glass.clear();
                main.set_canvas(None);
            });
            WINDOWS.with_borrow_mut(|windows| windows.remove(label));
            app.window_closed(label);
        }
        WindowEvent::RedrawRequested => {
            with(label, |main| main.present(&window));
        }
        WindowEvent::SurfaceResized(_) => {
            notify_system_glass_if_changed(label, window.as_ref());
            notify_display_hdr_if_changed(label);
            window.request_redraw();
        }
        WindowEvent::Moved(_) => {
            follow_monitor(label);
            notify_display_hdr_if_changed(label);
        }
        WindowEvent::ScaleFactorChanged { .. } => {
            change(label, Main::place);
            notify_display_hdr_if_changed(label);
        }
        WindowEvent::Occluded(occluded) => {
            let occluded = *occluded;
            let host = with(label, |main| {
                let changed = main.occluded != occluded;
                main.occluded = occluded;
                if !occluded && changed {
                    main.request_redraw();
                }
                changed.then(|| main.host()).flatten()
            })
            .flatten();
            if let Some(host) = host {
                host.was_hidden(i32::from(occluded));
                if !occluded {
                    host.invalidate(PaintElementType::VIEW);
                }
            }
            app.window_occluded(label, occluded);
        }
        WindowEvent::Focused(focused) => {
            let mut revealed = false;
            let host = with(label, |main| {
                if *focused && main.occluded {
                    main.occluded = false;
                    revealed = true;
                    main.request_redraw();
                }
                main.host()
            })
            .flatten();
            if *focused {
                enable_ime(label, window.as_ref());
                if revealed {
                    app.window_occluded(label, false);
                }
                app.window_focused(label);
            }
            if let Some(host) = host {
                if revealed {
                    host.was_hidden(0);
                    host.invalidate(PaintElementType::VIEW);
                }
                host.set_focus(i32::from(*focused));
            }
        }
        WindowEvent::ModifiersChanged(modifiers) => {
            with(label, |main| main.input.modifiers = modifiers.state());
        }
        WindowEvent::KeyboardInput { event, .. } => input::key(app, label, event),
        // While the canvas types, the input method composes into it, as
        // Photoshop's type composes inline; while a field of the page's has
        // the focus, into the field; and otherwise nowhere. A press on the
        // canvas blurs a field but leaves its caret, which a commit sent to
        // the page would type into.
        WindowEvent::Ime(ime) => {
            let mut field = false;
            change(label, |main| {
                field = main.input.field;
                let Some(canvas) = main
                    .canvas
                    .as_mut()
                    .filter(|canvas| !field && canvas.is_typing())
                else {
                    return;
                };
                let composed = match ime {
                    Ime::Preedit(text, cursor) => canvas.compose(text, *cursor),
                    // winit's commit replaces the composition without an
                    // empty preedit first (winit-core 0.31.0-beta.5,
                    // `Ime::Commit`), so it ends the composition here.
                    Ime::Commit(text) => {
                        canvas.compose("", None).and_then(|()| canvas.insert(text))
                    }
                    _ => Ok(()),
                };
                if let Err(error) = composed {
                    tracing::error!("the canvas failed the input method: {error:#}");
                }
            });
            if field && let Some(host) = with(label, |main| main.host()).flatten() {
                keys::send_ime(&host, ime);
            }
        }
        event => {
            if let Some(pointer) = Pointer::from_window_event(event) {
                input::pointer(app, label, window.as_ref(), pointer);
            }
        }
    }
}

/// Emits `events::SYSTEM_GLASS` to every open window after macOS Accessibility
/// display options (Reduce Transparency / Increase Contrast) change.
#[cfg(target_os = "macos")]
fn broadcast_system_glass() {
    let updates: Vec<(AppHandle<CefRuntime>, String, SystemGlass)> =
        WINDOWS.with_borrow_mut(|windows| {
            windows
                .iter_mut()
                .map(|(label, main)| {
                    let window = main.window();
                    let info = glass::system_glass(window.as_deref());
                    main.last_system_glass = Some(info);
                    main.request_redraw();
                    (main.handle.clone(), label.clone(), info)
                })
                .collect()
        });
    for (handle, label, info) in updates {
        events::SYSTEM_GLASS.tell_window(&handle, &label, info);
    }
}

/// Emits `events::SYSTEM_GLASS` for `label` when its native outer corner radius
/// or OS accessibility state changes (e.g. entering/exiting fullscreen).
fn notify_system_glass_if_changed(label: &str, window: &dyn Window) {
    let update = with(label, |main| {
        let info = glass::system_glass(Some(window));
        (main.last_system_glass != Some(info)).then(|| {
            main.last_system_glass = Some(info);
            (main.handle.clone(), info)
        })
    })
    .flatten();
    if let Some((handle, info)) = update {
        events::SYSTEM_GLASS.tell_window(&handle, label, info);
    }
}

/// Emits `events::DISPLAY_HDR` to every open window when macOS screen
/// parameters (connected display, HDR / EDR headroom, or color profile) change.
#[cfg(target_os = "macos")]
fn broadcast_display_hdr() {
    let updates: Vec<(AppHandle<CefRuntime>, String, DisplayHdrInfo)> =
        WINDOWS.with_borrow_mut(|windows| {
            windows
                .iter_mut()
                .map(|(label, main)| {
                    let info = main.current_display_hdr();
                    main.hdr_supported = info.hdr_supported;
                    main.last_display_hdr = Some(info);
                    main.request_redraw();
                    (main.handle.clone(), label.clone(), info)
                })
                .collect()
        });
    for (handle, label, info) in updates {
        events::DISPLAY_HDR.tell_window(&handle, &label, info);
    }
}

/// Emits `events::DISPLAY_HDR` for `label` when moving between monitors or
/// changing scale/surface alters HDR/EDR capability.
fn notify_display_hdr_if_changed(label: &str) {
    let update = with(label, |main| {
        let info = main.current_display_hdr();
        main.hdr_supported = info.hdr_supported;
        (main.last_display_hdr != Some(info)).then(|| {
            main.last_display_hdr = Some(info);
            main.request_redraw();
            (main.handle.clone(), info)
        })
    })
    .flatten();
    if let Some((handle, info)) = update {
        events::DISPLAY_HDR.tell_window(&handle, label, info);
    }
}

/// A page rectangle as the interface takes it.
fn bounds(rect: Rect) -> Bounds {
    Bounds {
        x: rect.x0,
        y: rect.y0,
        width: rect.width(),
        height: rect.height(),
    }
}

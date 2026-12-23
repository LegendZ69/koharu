//! What the interface sets on the canvas, and the window as it's composited.
//! The screen tells the camera when one of them moves it.

use std::{io::Cursor, sync::Arc};

use image::ImageFormat;
use koharu_canvas::{Brush, Colors, Grid, Rect, RubyEdit, Stamp, Story, Tool, Vec2, Wand};
use koharu_scene::{CharStyle, LayerId};
use serde::Deserialize;
use specta::Type;
use tauri::{State, Window, ipc::Response};
use tauri_runtime_cef::CefRuntime;

use crate::{
    app::App,
    screen::{DisplayHdrInfo, GlassAppearance, GlassRegion, GlassStyle, GlassTone, SystemGlass},
};

/// A canvas element's rectangle, in CSS pixels from the window's corner.
#[derive(Clone, Copy, Debug, Deserialize, Type)]
pub struct Viewport {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// The canvas element's rectangle, or none while the interface lays out no
/// canvas element.
#[tauri::command]
#[specta::specta]
pub fn set_viewport(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    viewport: Option<Viewport>,
) {
    app.screen(window.label())
        .set_viewport(viewport.map(|element| {
            Rect::from_origin_size(
                (element.x, element.y),
                (element.width.max(0.0), element.height.max(0.0)),
            )
        }));
}

#[tauri::command]
#[specta::specta]
pub fn set_tool(app: State<'_, Arc<App>>, window: Window<CefRuntime>, tool: Tool) {
    tracing::info!(?tool, window = window.label(), "tool");
    app.screen(window.label()).set_tool(Arc::clone(&app), tool);
}

#[tauri::command]
#[specta::specta]
pub fn set_brush(app: State<'_, Arc<App>>, window: Window<CefRuntime>, brush: Brush) {
    app.screen(window.label()).set_brush(brush);
}

#[tauri::command]
#[specta::specta]
pub fn set_wand(app: State<'_, Arc<App>>, window: Window<CefRuntime>, wand: Wand) {
    app.screen(window.label()).set_wand(wand);
}

#[tauri::command]
#[specta::specta]
pub fn set_stamp(app: State<'_, Arc<App>>, window: Window<CefRuntime>, stamp: Stamp) {
    app.screen(window.label()).set_stamp(stamp);
}

#[tauri::command]
#[specta::specta]
pub fn set_colors(app: State<'_, Arc<App>>, window: Window<CefRuntime>, colors: Colors) {
    app.screen(window.label()).set_colors(colors);
}

/// Whether the Story panel shows, and the text whose entry the pointer is
/// on, which the canvas numbers and outlines.
#[tauri::command]
#[specta::specta]
pub fn set_story(app: State<'_, Arc<App>>, window: Window<CefRuntime>, story: Story) {
    app.screen(window.label()).set_story(story);
}

/// Whether the page shows its scan alone, as Lightroom's Before view shows a
/// photo without its edits.
#[tauri::command]
#[specta::specta]
pub fn set_original(app: State<'_, Arc<App>>, window: Window<CefRuntime>, original: bool) {
    app.screen(window.label()).set_original(original);
}

/// Whether scrolling past the top or bottom edge of the page steps to the
/// previous or next page.
#[tauri::command]
#[specta::specta]
pub fn set_scroll_pages(app: State<'_, Arc<App>>, window: Window<CefRuntime>, scroll_pages: bool) {
    app.screen(window.label()).set_scroll_pages(scroll_pages);
}

/// Scrolls the canvas by `dx` and `dy` CSS pixels.
#[tauri::command]
#[specta::specta]
pub fn scroll(app: State<'_, Arc<App>>, window: Window<CefRuntime>, dx: f64, dy: f64) {
    app.screen(window.label()).scroll(Vec2::new(dx, dy));
}

/// Whether the rulers show along the canvas's top and left, as Photoshop's
/// View → Rulers.
#[tauri::command]
#[specta::specta]
pub fn set_rulers(app: State<'_, Arc<App>>, window: Window<CefRuntime>, rulers: bool) {
    app.screen(window.label()).set_rulers(rulers);
}

/// The grid over the page, and whether a drag snaps to it.
#[tauri::command]
#[specta::specta]
pub fn set_grid(app: State<'_, Arc<App>>, window: Window<CefRuntime>, grid: Grid) {
    app.screen(window.label()).set_grid(grid);
}

/// Fits the page in the canvas, as the fit shortcut does.
#[tauri::command]
#[specta::specta]
pub fn fit(app: State<'_, Arc<App>>, window: Window<CefRuntime>) {
    app.screen(window.label()).fit();
}

/// Fills the canvas's width from the top of the page, staying active across
/// scrolling, viewport changes, and page switches until zoom changes.
#[tauri::command]
#[specta::specta]
pub fn fit_width(app: State<'_, Arc<App>>, window: Window<CefRuntime>) {
    app.screen(window.label()).fit_width();
}

/// Zooms about the canvas's centre, `zoom` CSS pixels to a page pixel, as
/// the status bar's slider sets it.
#[tauri::command]
#[specta::specta]
pub fn set_zoom(app: State<'_, Arc<App>>, window: Window<CefRuntime>, zoom: f64) {
    app.screen(window.label()).zoom_to(zoom);
}

/// Puts the view upright, as Photoshop's Reset View and a double click on its
/// Rotate View tool do.
#[tauri::command]
#[specta::specta]
pub fn reset_view(app: State<'_, Arc<App>>, window: Window<CefRuntime>) {
    app.screen(window.label()).reset_turn();
}

/// The selection the Layers panel made.
#[tauri::command]
#[specta::specta]
pub fn select(app: State<'_, Arc<App>>, window: Window<CefRuntime>, layers: Vec<LayerId>) {
    app.screen(window.label()).select(Arc::clone(&app), layers);
}

/// Moves the selection `dx` and `dy` page pixels with the Move tool, as
/// Photoshop's arrow keys nudge it.
#[tauri::command]
#[specta::specta]
pub fn nudge(app: State<'_, Arc<App>>, window: Window<CefRuntime>, dx: f64, dy: f64) {
    app.screen(window.label())
        .nudge(Arc::clone(&app), Vec2::new(dx, dy));
}

/// Drops the area the marquee, the lasso, and the magic wand marked, as
/// Photoshop's Deselect does.
#[tauri::command]
#[specta::specta]
pub fn deselect(app: State<'_, Arc<App>>, window: Window<CefRuntime>) {
    app.screen(window.label()).deselect();
}

/// Shows or hides native window controls (macOS traffic lights) for borderless reading.
#[tauri::command]
#[specta::specta]
pub fn set_window_controls_visible(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    visible: bool,
) {
    app.screen(window.label())
        .set_window_controls_visible(visible);
}

/// Reads current OS Liquid Glass capabilities, public Accessibility display
/// preferences, and this window's native outer corner radius on the main thread.
#[tauri::command]
#[specta::specta]
pub async fn get_system_glass(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
) -> super::Result<SystemGlass> {
    Ok(app.screen(window.label()).system_glass().await)
}

/// Configures native Liquid Glass style, OS window appearance, and backing tone.
#[tauri::command]
#[specta::specta]
pub fn set_window_glass(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    style: GlassStyle,
    appearance: GlassAppearance,
    tone: GlassTone,
) {
    app.screen(window.label())
        .set_window_glass(style, appearance, tone);
}

/// Sets the native `NSGlassEffectView` regions over the window, in CSS pixels (DIPs).
#[tauri::command]
#[specta::specta]
pub fn set_glass_regions(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    regions: Vec<GlassRegion>,
) {
    app.screen(window.label()).set_glass_regions(regions);
}

/// Detects HDR, Dolby Vision, wide color gamut, and EDR headroom for the
/// calling window's active display.
#[tauri::command]
#[specta::specta]
pub async fn get_display_hdr(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
) -> super::Result<DisplayHdrInfo> {
    Ok(app.screen(window.label()).display_hdr().await)
}

/// Enables or disables HDR / Dolby Vision (EDR) compositing live on the
/// calling window.
#[tauri::command]
#[specta::specta]
pub async fn set_hdr_enabled(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    enabled: bool,
) -> super::Result<DisplayHdrInfo> {
    Ok(app.screen(window.label()).set_hdr_enabled(enabled).await)
}

/// The type bar's character settings for the text being typed.
#[tauri::command]
#[specta::specta]
pub fn style_typing(app: State<'_, Arc<App>>, window: Window<CefRuntime>, patch: CharStyle) {
    app.screen(window.label()).style_typing(patch);
}

/// What the type bar's ruby field does while typing.
#[tauri::command]
#[specta::specta]
pub fn annotate_typing(app: State<'_, Arc<App>>, window: Window<CefRuntime>, edit: RubyEdit) {
    app.screen(window.label()).annotate_typing(edit);
}

/// The window as it's composited, as PNG bytes.
#[tauri::command]
pub async fn capture(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
) -> Result<Response, String> {
    let image = app
        .screen(window.label())
        .capture()
        .await
        .map_err(|_| "the window closed before it drew".to_owned())?;
    let mut png = Cursor::new(Vec::new());
    image
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|error| error.to_string())?;
    Ok(Response::new(png.into_inner()))
}

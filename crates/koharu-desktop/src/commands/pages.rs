//! The pages: the one the canvas shows, and the pages rail's thumbnails.

use std::sync::Arc;

use anyhow::{Context as _, anyhow, ensure};
use image::{ExtendedColorType, ImageEncoder as _, codecs::jpeg::JpegEncoder};
use koharu_scene::PageId;
use tauri::{State, Window};
use tauri_runtime_cef::CefRuntime;

use super::{Bytes, Result};
use crate::{
    app::{App, FacingPage},
    events,
};

/// How tall a thumbnail is, in pixels.
const HEIGHT: u32 = 256;

/// How wide a thumbnail can be, in pixels: libwebp's `WEBP_MAX_DIMENSION`,
/// which the webp crate doesn't export.
const WEBP_WIDEST: u32 = 16_383;

/// JPEG's maximum dimension per side.
const JPEG_MAX_DIMENSION: u32 = 65_535;

/// The page as it renders, `HEIGHT` pixels tall, or `WEBP_WIDEST` wide for a
/// page too wide for that, as WebP: drawn twice as large and shrunk, as masks'
/// edges are jagged drawn at that size.
#[tauri::command]
#[specta::specta]
pub async fn get_page_thumbnail(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    page: PageId,
) -> Result<Bytes> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || {
        let session = app.session(&label)?;
        let frame = app.renderer.passing().render(&session.lock(), page)?;
        let area = frame.area();
        ensure!(!area.is_zero_area(), "the page is empty");
        // A page wider than `WEBP_WIDEST` at `HEIGHT` shrinks to fit it, as
        // libwebp can't encode past it. Any other page keeps `HEIGHT` exactly,
        // which scaling its height by `HEIGHT / height` can round down from.
        let width = area.width() * f64::from(HEIGHT) / area.height();
        let shrink = (f64::from(WEBP_WIDEST) / width).min(1.0);
        let (width, height) = (
            (width * shrink).max(1.0) as u32,
            (f64::from(HEIGHT) * shrink).max(1.0) as u32,
        );
        let drawn = frame.rasterize_scaled(width * 2, height * 2)?;
        let image = image::imageops::thumbnail(&drawn, width, height);
        let encoder = webp::Encoder::from_rgba(image.as_raw(), image.width(), image.height());
        let encoded = encoder
            .encode_simple(false, 80.0)
            .map_err(|error| anyhow!("libwebp failed with {error:?}"))?;
        Ok(Bytes(encoded.to_vec()))
    })
    .await??)
}

/// The page as it renders for the reader, optionally showing only the original
/// scan without layers, scaled down to `max_width` when wider, encoded as JPEG.
#[tauri::command]
#[specta::specta]
pub async fn get_page_image(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    page: PageId,
    original: bool,
    max_width: Option<u32>,
) -> Result<Bytes> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || {
        let session = app.session(&label)?;
        let frame = app.renderer.passing().render(&session.lock(), page)?;
        let scan = original
            .then(|| frame.background().map(|bg| bg.cropped()))
            .flatten();
        let target = scan.as_ref().unwrap_or(&frame);
        let area = target.area();
        ensure!(!area.is_zero_area(), "the page is empty");
        let native_w = area.width().max(1.0);
        let native_h = area.height().max(1.0);
        let mut scale = 1.0_f64;
        if let Some(limit) = max_width.filter(|&w| w > 0) {
            scale = scale.min(f64::from(limit) / native_w);
        }
        scale = scale.min(f64::from(JPEG_MAX_DIMENSION) / native_w.max(native_h));
        let drawn = if scale < 0.999 {
            let width = (native_w * scale).round().max(1.0) as u32;
            let height = (native_h * scale).round().max(1.0) as u32;
            target.rasterize_scaled(width, height)?
        } else {
            target.rasterize()?.image
        };
        let (width, height) = drawn.dimensions();
        let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
        for &[r, g, b, a] in drawn.as_raw().as_chunks::<4>().0 {
            if a == u8::MAX {
                rgb.extend_from_slice(&[r, g, b]);
            } else {
                let alpha = u16::from(a);
                let inv = 255 - alpha;
                rgb.push(((u16::from(r) * alpha + 255 * inv + 127) / 255) as u8);
                rgb.push(((u16::from(g) * alpha + 255 * inv + 127) / 255) as u8);
                rgb.push(((u16::from(b) * alpha + 255 * inv + 127) / 255) as u8);
            }
        }
        let mut encoded = Vec::new();
        JpegEncoder::new_with_quality(&mut encoded, 92).write_image(
            &rgb,
            width,
            height,
            ExtendedColorType::Rgb8,
        )?;
        Ok(Bytes(encoded))
    })
    .await??)
}

/// The page the canvas shows.
#[tauri::command]
#[specta::specta]
pub fn get_shown_page(app: State<'_, Arc<App>>, window: Window<CefRuntime>) -> Option<PageId> {
    app.workspace(window.label())
        .project
        .lock()
        .as_ref()
        .and_then(|project| project.page)
}

/// Shows `page` on the canvas, with `facing` beside it in a two-page spread.
#[tauri::command]
#[specta::specta]
pub async fn show(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    page: PageId,
    facing: Option<FacingPage>,
) -> Result<()> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    let screen = app.screen(&label);
    // The interface's frame with a new layout waits for the page.
    let showing = screen.showing();
    // Typing on the page shown commits before the page changes.
    screen.finish_typing(Arc::clone(&app)).await;
    Ok(tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let _showing = showing;
        let ws = app.workspace(&label);
        let (alone, project_path) = {
            let mut project = ws.project.lock();
            let project = project.as_mut().context("no project is open")?;
            let session_guard = project.session.lock();
            let pages = session_guard.project();
            let path = session_guard.path().to_path_buf();
            drop(session_guard);
            pages.page(page)?;
            if let Some(facing) = facing {
                pages.page(facing.page)?;
            }
            // Only the facing page goes, as when the reader leaves: the
            // canvas has the page, and drops the other without a render.
            let alone = project.page == Some(page) && project.facing.is_some() && facing.is_none();
            project.page = Some(page);
            project.page_order = pages.pages().map(|page| page.id).collect();
            project.facing = facing;
            (alone, path)
        };
        app.library.save_last_page(&project_path, page);
        app.emit_to(&label, events::PAGE, Some(page));
        if alone {
            screen.show_alone();
            Ok(())
        } else {
            app.refresh(&label)
        }
    })
    .await??)
}

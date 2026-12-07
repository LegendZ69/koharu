//! The open project through the scene's own protocol: the reads and edits the
//! agent and MCP make, and the History panel's steps. Each edit is one undo
//! step, labelled by a key the interface translates.

use std::sync::Arc;

use koharu_scene::{Answer, Change, Edit, Query};
use tauri::{State, Window};
use tauri_runtime_cef::CefRuntime;

use super::Result;
use crate::app::App;

#[tauri::command]
#[specta::specta]
pub async fn query(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    query: Query,
) -> Result<Answer> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        Ok(app.session(&label)?.lock().query(query)?)
    })
    .await??)
}

#[tauri::command]
#[specta::specta]
pub async fn edit(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    edit: Edit,
) -> Result<Change> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || app.edit(&label, edit)).await??)
}

#[tauri::command]
#[specta::specta]
pub async fn undo(app: State<'_, Arc<App>>, window: Window<CefRuntime>) -> Result<()> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        app.session(&label)?.lock().undo()?;
        Ok(())
    })
    .await??)
}

#[tauri::command]
#[specta::specta]
pub async fn redo(app: State<'_, Arc<App>>, window: Window<CefRuntime>) -> Result<()> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        app.session(&label)?.lock().redo()?;
        Ok(())
    })
    .await??)
}

/// Goes to the project as it was after `step` steps, as a click in
/// Photoshop's History panel does; 0 is the project as it opened.
#[tauri::command]
#[specta::specta]
pub async fn go_to(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    step: usize,
) -> Result<()> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        app.session(&label)?.lock().go_to(step)?;
        Ok(())
    })
    .await??)
}

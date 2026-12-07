//! The projects folder and each window's open project.

use std::sync::Arc;

use anyhow::ensure;
use tauri::{AppHandle, State, Window};
use tauri_plugin_opener::OpenerExt as _;
use tauri_runtime_cef::CefRuntime;

use super::Result;
use crate::app::App;

#[tauri::command]
#[specta::specta]
pub fn list_projects(app: State<'_, Arc<App>>) -> Result<Vec<String>> {
    Ok(app.library.list()?)
}

/// Creates a project and opens it in the calling window.
#[tauri::command]
#[specta::specta]
pub async fn create(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    name: String,
) -> Result<()> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || {
        let session = app.library.create(&name)?;
        app.open(&label, name, session)
    })
    .await??)
}

/// Opens a managed project in the calling window, or focuses whichever other
/// window already holds it.
#[tauri::command]
#[specta::specta]
pub async fn open(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    name: String,
) -> Result<()> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || app.open_managed(&label, name)).await??)
}

/// Opens a new editor window, optionally opening `project` in it (or focusing
/// whichever window already holds `project`).
#[tauri::command]
#[specta::specta]
pub async fn new_window(app: State<'_, Arc<App>>, project: Option<String>) -> Result<()> {
    app.new_window(project).await?;
    Ok(())
}

/// Deletes a project, closing it first in whichever window holds it.
#[tauri::command]
#[specta::specta]
pub fn delete_project(app: State<'_, Arc<App>>, name: String) -> Result<()> {
    if let Some(owner) = app.find_project_window(&name) {
        app.close(&owner);
    }
    Ok(app.library.delete(&name)?)
}

/// Renames a project on disk. Fails if any window currently holds it open.
#[tauri::command]
#[specta::specta]
pub async fn rename_project(
    app: State<'_, Arc<App>>,
    name: String,
    new_name: String,
) -> Result<()> {
    let app = Arc::clone(&app);
    Ok(tokio::task::spawn_blocking(move || {
        ensure!(
            !app.is_project_open(&name),
            "close {name:?} before renaming it"
        );
        app.library.rename(&name, &new_name)
    })
    .await??)
}

/// Duplicates a project on disk with a fresh id and returns the new project's name.
#[tauri::command]
#[specta::specta]
pub async fn duplicate_project(
    app: State<'_, Arc<App>>,
    name: String,
    new_name: Option<String>,
) -> Result<String> {
    let app = Arc::clone(&app);
    Ok(tokio::task::spawn_blocking(move || {
        ensure!(
            !app.is_project_open(&name),
            "close {name:?} before duplicating it"
        );
        app.library.duplicate(&name, new_name.as_deref())
    })
    .await??)
}

/// Reveals a project file in the system file manager, or opens the projects
/// folder when `name` is omitted.
#[tauri::command]
#[specta::specta]
pub fn reveal_project(
    handle: AppHandle<CefRuntime>,
    app: State<'_, Arc<App>>,
    name: Option<String>,
) -> Result<()> {
    match name {
        Some(name) => {
            let path = app.library.file_path(&name)?;
            handle
                .opener()
                .reveal_item_in_dir(path)
                .map_err(anyhow::Error::from)?;
        }
        None => {
            handle
                .opener()
                .open_path(app.library.root().to_string_lossy(), None::<&str>)
                .map_err(anyhow::Error::from)?;
        }
    }
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn close(app: State<'_, Arc<App>>, window: Window<CefRuntime>) {
    app.close(window.label());
}

/// The calling window's open project name, for an interface that loaded after it opened.
#[tauri::command]
#[specta::specta]
pub fn get_open_project(app: State<'_, Arc<App>>, window: Window<CefRuntime>) -> Option<String> {
    app.workspace(window.label())
        .project
        .lock()
        .as_ref()
        .map(|project| project.name.clone())
}

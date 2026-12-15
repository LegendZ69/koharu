//! The projects folder and each window's open project.

use std::{path::PathBuf, sync::Arc};

use anyhow::ensure;
use serde::Deserialize;
use specta::Type;
use tauri::{AppHandle, State, Window};
use tauri_plugin_opener::OpenerExt as _;
use tauri_runtime_cef::CefRuntime;

use super::Result;
use crate::{app::App, library::ProjectSummary};

#[derive(Clone, Debug, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum StartImportSource {
    Files,
    Folder,
}

#[derive(Clone, Copy, Debug, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum MangayomiAction {
    Locate,
    Read,
}

#[tauri::command]
#[specta::specta]
pub async fn list_projects(app: State<'_, Arc<App>>) -> Result<Vec<ProjectSummary>> {
    let app = Arc::clone(&app);
    Ok(tokio::task::spawn_blocking(move || {
        app.library
            .list_summaries(|name| app.open_project_stats(name))
    })
    .await??)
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

/// Picks files or a folder, creates a new project (using `name` when provided
/// or deriving it from the picked files/folder), opens it in the calling
/// window, and imports the selected pages. Returns `false` if the dialog was
/// cancelled.
#[tauri::command]
#[specta::specta]
pub async fn create_from_import(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    source: StartImportSource,
    name: Option<String>,
) -> Result<bool> {
    let dialog = rfd::AsyncFileDialog::new().set_parent(&window);
    let picked: Vec<PathBuf> = match source {
        StartImportSource::Files => {
            let extensions = crate::commands::import::EXTENSIONS.map(|e| {
                if cfg!(target_os = "linux") {
                    String::from_iter(e.chars().map(|c| format!("[{c}{}]", c.to_uppercase())))
                } else {
                    e.to_owned()
                }
            });
            match dialog.add_filter("Pages", &extensions).pick_files().await {
                Some(files) if !files.is_empty() => {
                    files.iter().map(|file| file.path().to_owned()).collect()
                }
                _ => return Ok(false),
            }
        }
        StartImportSource::Folder => match dialog.pick_folder().await {
            Some(folder) => vec![folder.path().to_owned()],
            None => return Ok(false),
        },
    };
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    tokio::task::spawn_blocking(move || -> anyhow::Result<bool> {
        let picked: Vec<PathBuf> = picked
            .into_iter()
            .map(crate::commands::import::resolve_path)
            .collect();
        let raw = crate::commands::import::default_project_name(&picked);
        let loaded = crate::commands::import::read_paths(picked)?;
        if loaded.is_empty() {
            anyhow::bail!("there are no pages to import");
        }
        let explicit = name
            .as_deref()
            .map(str::trim)
            .filter(|candidate| !candidate.is_empty())
            .map(str::to_owned);
        let (project_name, session) = match explicit {
            Some(explicit) => {
                let session = app.library.create(&explicit)?;
                (explicit, session)
            }
            None => app.library.create_unique(&raw)?,
        };
        app.open(&label, project_name.clone(), session)?;
        if let Err(error) = crate::commands::import::add(&app, &label, loaded) {
            app.close(&label);
            let _ = app.library.delete(&project_name);
            return Err(error);
        }
        Ok(true)
    })
    .await??;
    Ok(true)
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

/// Opens a managed project in Better Mangayomi (falling back to Mangayomi or the
/// system `mangayomi://` URL handler): `locate` jumps to the linked manga or
/// Koharu Hub entry, while `read` opens the `.khr` project directly in
/// Mangayomi's native reader (optionally at 0-based `page`).
#[tauri::command]
#[specta::specta]
pub fn open_in_mangayomi(
    handle: AppHandle<CefRuntime>,
    app: State<'_, Arc<App>>,
    name: String,
    action: MangayomiAction,
    page: Option<u32>,
) -> Result<()> {
    let path = app.library.file_path(&name)?;
    let endpoint = match action {
        MangayomiAction::Locate => "mangayomi://koharu/locate",
        MangayomiAction::Read => "mangayomi://koharu/read",
    };
    let mut url = url::Url::parse(endpoint).map_err(anyhow::Error::from)?;
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("name", &name);
        pairs.append_pair("path", &path.to_string_lossy());
        if let Some(page) = page {
            pairs.append_pair("page", &page.to_string());
        }
    }

    #[cfg(target_os = "macos")]
    {
        let mut candidates = vec![
            PathBuf::from("/Applications/Better Mangayomi.app"),
            PathBuf::from("/Applications/Mangayomi.app"),
        ];
        if let Some(home) = dirs::home_dir() {
            candidates.insert(1, home.join("Applications/Better Mangayomi.app"));
            candidates.push(home.join("Applications/Mangayomi.app"));
        }
        if let Some(bundle) = candidates.into_iter().find(|candidate| candidate.is_dir()) {
            let status = std::process::Command::new("/usr/bin/open")
                .arg("-a")
                .arg(&bundle)
                .arg(url.as_str())
                .status()
                .map_err(anyhow::Error::from)?;
            if !status.success() {
                return Err(anyhow::anyhow!(
                    "failed to open {} with {}",
                    bundle.display(),
                    url.as_str()
                )
                .into());
            }
            return Ok(());
        }
    }

    handle
        .opener()
        .open_url(url.as_str(), None::<&str>)
        .map_err(anyhow::Error::from)?;
    Ok(())
}

/// Opens dropped `.khr` projects or creates/opens a project from dropped
/// images, archives, PDFs, or folders and imports them into the calling window.
#[tauri::command]
#[specta::specta]
pub async fn open_paths(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    paths: Vec<PathBuf>,
) -> Result<()> {
    let app = Arc::clone(&app);
    let label = window.label().to_owned();
    Ok(tokio::task::spawn_blocking(move || app.open_paths(&label, paths)).await??)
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

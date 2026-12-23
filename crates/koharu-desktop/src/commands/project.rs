//! The projects folder and each window's open project.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::ensure;
use serde::Deserialize;
use specta::Type;
use tauri::{AppHandle, State, Window};
use tauri_plugin_opener::OpenerExt as _;
use tauri_runtime_cef::CefRuntime;

use super::Result;
use crate::{
    app::App,
    library::{DeletedProject, ProjectSummary, RestoredProject},
};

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
    LocalSource,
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

/// Moves a project into session trash so deletion can be undone, closing it
/// first in whichever window holds it and staging its matching Mangayomi and
/// AnymeX local source files/entries.
#[tauri::command]
#[specta::specta]
pub async fn delete_project(app: State<'_, Arc<App>>, name: String) -> Result<DeletedProject> {
    let app = Arc::clone(&app);
    let blocking_app = Arc::clone(&app);
    let deleted = tokio::task::spawn_blocking(move || -> anyhow::Result<DeletedProject> {
        if let Some(owner) = blocking_app.find_project_window(&name) {
            blocking_app.close(&owner);
        }
        let external = matching_external_local_source_entries(&name);
        let external_count = external.len();
        let (deleted, evicted) = blocking_app.library.trash(&name, external)?;
        if external_count > 0 {
            tracing::info!(
                project = %name,
                staged = external_count,
                "staged matching Mangayomi/AnymeX local source entries for undo"
            );
        }
        for purged in evicted {
            blocking_app.cancel_delete_notify(&purged.id);
            notify_running_external_deleted(&purged.name, Some(&purged.original_path));
        }
        blocking_app.notify_projects_changed();
        Ok(deleted)
    })
    .await??;
    app.schedule_delete_notify(deleted.id.clone());
    Ok(deleted)
}

/// Lists deleted projects in delete history that can still be restored, newest first.
#[tauri::command]
#[specta::specta]
pub fn list_deleted_projects(app: State<'_, Arc<App>>) -> Vec<DeletedProject> {
    app.library.list_trashed()
}

/// Restores either the deleted project with `id` or the most recently deleted
/// project when `id` is omitted.
#[tauri::command]
#[specta::specta]
pub async fn undo_delete_project(
    app: State<'_, Arc<App>>,
    id: Option<String>,
) -> Result<Option<RestoredProject>> {
    let app = Arc::clone(&app);
    Ok(tokio::task::spawn_blocking(move || {
        let restored = app.library.restore(id.as_deref())?;
        if let Some(ref item) = restored {
            app.cancel_delete_notify(&item.id);
            app.notify_projects_changed();
        }
        anyhow::Ok(restored)
    })
    .await??)
}

/// Permanently removes either the deleted project with `id` from delete history
/// or clears the entire delete history when `id` is omitted.
#[tauri::command]
#[specta::specta]
pub async fn purge_deleted_projects(app: State<'_, Arc<App>>, id: Option<String>) -> Result<u32> {
    let app = Arc::clone(&app);
    Ok(tokio::task::spawn_blocking(move || {
        let removed = match id {
            Some(target) => {
                app.cancel_delete_notify(&target);
                match app.library.purge_trashed(&target) {
                    Some(pending) => {
                        if let Some(purged) = pending {
                            notify_running_external_deleted(
                                &purged.name,
                                Some(&purged.original_path),
                            );
                        }
                        1
                    }
                    None => 0,
                }
            }
            None => {
                app.cancel_all_delete_notifies();
                let (removed, pending) = app.library.purge_trash();
                for purged in pending {
                    notify_running_external_deleted(&purged.name, Some(&purged.original_path));
                }
                removed
            }
        };
        if removed > 0 {
            app.notify_projects_changed();
        }
        anyhow::Ok(removed as u32)
    })
    .await??)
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
        app.library.rename(&name, &new_name)?;
        app.notify_projects_changed();
        anyhow::Ok(())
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
        let created = app.library.duplicate(&name, new_name.as_deref())?;
        app.notify_projects_changed();
        anyhow::Ok(created)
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
/// Local Source entry, `local_source` opens Local Source filtered to the
/// project, and `read` opens the `.khr` project directly in Mangayomi's native
/// reader (optionally at 0-based `page`).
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
    app.library.touch(&name);
    app.notify_projects_changed();
    let endpoint = match action {
        MangayomiAction::Locate => "mangayomi://koharu/locate",
        MangayomiAction::Read => "mangayomi://koharu/read",
        MangayomiAction::LocalSource => "mangayomi://koharu/local",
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
        if let Some(bundle) = find_mangayomi_macos_bundle() {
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

/// Opens a managed project in Better AnymeX (falling back to AnymeX or the
/// system `anymex://` URL handler): `locate` jumps to the linked manga or
/// Koharu Hub, `local_source` opens Local Library filtered to the project, and
/// `read` opens the `.khr` project directly in AnymeX's native manga reader
/// (optionally at 0-based `page`).
#[tauri::command]
#[specta::specta]
pub fn open_in_anymex(
    handle: AppHandle<CefRuntime>,
    app: State<'_, Arc<App>>,
    name: String,
    action: MangayomiAction,
    page: Option<u32>,
) -> Result<()> {
    let path = app.library.file_path(&name)?;
    app.library.touch(&name);
    app.notify_projects_changed();
    let endpoint = match action {
        MangayomiAction::Locate => "anymex://koharu/locate",
        MangayomiAction::Read => "anymex://koharu/read",
        MangayomiAction::LocalSource => "anymex://koharu/local",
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
        if let Some(bundle) = find_anymex_macos_bundle() {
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

#[cfg(target_os = "macos")]
fn find_mangayomi_macos_bundle() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("/Applications/Better Mangayomi.app"),
        PathBuf::from("/Applications/Mangayomi.app"),
    ];
    if let Some(home) = dirs::home_dir() {
        candidates.insert(1, home.join("Applications/Better Mangayomi.app"));
        candidates.push(home.join("Applications/Mangayomi.app"));
    }
    candidates.into_iter().find(|candidate| candidate.is_dir())
}

#[cfg(target_os = "macos")]
fn find_anymex_macos_bundle() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("/Applications/Better AnymeX.app"),
        PathBuf::from("/Applications/AnymeX.app"),
    ];
    if let Some(home) = dirs::home_dir() {
        candidates.insert(1, home.join("Applications/Better AnymeX.app"));
        candidates.push(home.join("Applications/AnymeX.app"));
    }
    candidates.into_iter().find(|candidate| candidate.is_dir())
}

fn anymex_local_source_dirs_from_base(anymex_base: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![
        anymex_base.join("local").join("manga"),
        anymex_base.join("koharu_translated"),
    ];
    let config_path = anymex_base.join("koharu_integration.json");
    if let Ok(raw) = std::fs::read_to_string(&config_path)
        && let Ok(json) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(custom) = json
            .get("customOutputDirectory")
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty())
    {
        dirs.push(PathBuf::from(custom));
    }
    let mut seen = HashSet::new();
    dirs.retain(|dir| seen.insert(dir.clone()));
    dirs
}

pub(crate) fn notify_running_external_deleted(project_name: &str, project_path: Option<&Path>) {
    notify_running_mangayomi_deleted(project_name, project_path);
    notify_running_anymex_deleted(project_name, project_path);
}

fn matching_external_local_source_entries(project_name: &str) -> Vec<PathBuf> {
    let Some(docs) = dirs::document_dir().or_else(|| dirs::home_dir().map(|h| h.join("Documents")))
    else {
        return Vec::new();
    };
    let mut dirs = mangayomi_local_source_dirs_from_base(&docs.join("Mangayomi"));
    dirs.extend(anymex_local_source_dirs_from_base(&docs.join("AnymeX")));
    let mut seen = HashSet::new();
    dirs.retain(|dir| seen.insert(dir.clone()));
    find_matching_local_source_in_dirs(project_name, &dirs)
}

fn notify_running_anymex_deleted(project_name: &str, project_path: Option<&Path>) {
    #[cfg(target_os = "macos")]
    {
        let running = std::process::Command::new("/usr/bin/pgrep")
            .args(["-f", "AnymeX.app/Contents/MacOS"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !running {
            return;
        }
        let Some(bundle) = find_anymex_macos_bundle() else {
            return;
        };
        let Ok(mut url) = url::Url::parse("anymex://koharu/deleted") else {
            return;
        };
        {
            let mut pairs = url.query_pairs_mut();
            pairs.append_pair("name", project_name);
            if let Some(path) = project_path {
                pairs.append_pair("path", &path.to_string_lossy());
            }
        }
        let _ = std::process::Command::new("/usr/bin/open")
            .arg("-g")
            .arg("-a")
            .arg(&bundle)
            .arg(url.as_str())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (project_name, project_path);
    }
}

fn mangayomi_local_source_dirs_from_base(mangayomi_base: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![
        mangayomi_base.join("local"),
        mangayomi_base.join("koharu_translated"),
    ];
    let config_path = mangayomi_base.join("koharu_integration.json");
    if let Ok(raw) = std::fs::read_to_string(&config_path)
        && let Ok(json) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(custom) = json
            .get("customOutputDirectory")
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty())
    {
        dirs.push(PathBuf::from(custom));
    }
    let mut seen = HashSet::new();
    dirs.retain(|dir| seen.insert(dir.clone()));
    dirs
}

fn find_matching_local_source_in_dirs(project_name: &str, dirs: &[PathBuf]) -> Vec<PathBuf> {
    let target_clean = strip_translated_suffix(project_name);
    let target_fold = fold_title(&target_clean);
    let target_raw_fold = fold_title(project_name);
    if target_raw_fold.is_empty() {
        return Vec::new();
    }
    let target_norm = normalize_title(&target_clean);
    let target_gallery = extract_gallery_id(project_name);

    let mut matched = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file_name.starts_with('.') {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            let stem = if meta.is_dir() {
                file_name.to_owned()
            } else {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(file_name)
                    .to_owned()
            };
            let stem_clean = strip_translated_suffix(&stem);
            let stem_fold = fold_title(&stem_clean);
            let stem_raw_fold = fold_title(&stem);
            let stem_norm = normalize_title(&stem_clean);

            let matches = stem_raw_fold == target_raw_fold
                || (!target_fold.is_empty() && stem_fold == target_fold)
                || (target_norm.len() >= 3 && stem_norm == target_norm)
                || target_gallery
                    .as_deref()
                    .zip(extract_gallery_id(&stem).as_deref())
                    .is_some_and(|(a, b)| a == b);

            if matches {
                matched.push(path);
            }
        }
    }
    matched
}

fn notify_running_mangayomi_deleted(project_name: &str, project_path: Option<&Path>) {
    #[cfg(target_os = "macos")]
    {
        let running = std::process::Command::new("/usr/bin/pgrep")
            .args(["-f", "Mangayomi.app/Contents/MacOS"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !running {
            return;
        }
        let Some(bundle) = find_mangayomi_macos_bundle() else {
            return;
        };
        let Ok(mut url) = url::Url::parse("mangayomi://koharu/deleted") else {
            return;
        };
        {
            let mut pairs = url.query_pairs_mut();
            pairs.append_pair("name", project_name);
            if let Some(path) = project_path {
                pairs.append_pair("path", &path.to_string_lossy());
            }
        }
        let _ = std::process::Command::new("/usr/bin/open")
            .arg("-g")
            .arg("-a")
            .arg(&bundle)
            .arg(url.as_str())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (project_name, project_path);
    }
}

fn strip_translated_suffix(title: &str) -> String {
    let trimmed = title.trim();
    let lower = trimmed.to_lowercase();
    for suffix in [
        "(koharu)",
        "[koharu]",
        "(translated)",
        "[translated]",
        "(en)",
        "[en]",
    ] {
        if lower.ends_with(suffix) {
            let cut = trimmed.len().saturating_sub(suffix.len());
            if trimmed.is_char_boundary(cut) {
                return trimmed[..cut].trim().to_owned();
            }
        }
    }
    trimmed.to_owned()
}

fn fold_title(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(*c, '\u{0300}'..='\u{036f}' | '\u{3099}' | '\u{309a}' | '\u{200b}'..='\u{200d}' | '\u{feff}'))
        .collect::<String>()
        .to_lowercase()
        .trim()
        .to_owned()
}

fn normalize_title(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn extract_gallery_id(s: &str) -> Option<String> {
    let lower = s.to_lowercase();
    for prefix in ["nhentai", "exhentai", "hitomi", "pixiv", "eh"] {
        let mut search_from = 0;
        while let Some(rel) = lower[search_from..].find(prefix) {
            let start = search_from + rel;
            let boundary_before = start == 0
                || !lower[..start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric);
            let after_prefix = start + prefix.len();
            if boundary_before && after_prefix < lower.len() {
                let mut rest = &lower[after_prefix..];
                if let Some(first) = rest.chars().next()
                    && matches!(first, '-' | '_' | ' ')
                {
                    rest = &rest[first.len_utf8()..];
                }
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                let after_digits = &rest[digits.len()..];
                let boundary_after = after_digits
                    .chars()
                    .next()
                    .is_none_or(|c| !c.is_alphanumeric());
                if digits.len() >= 4 && boundary_after {
                    return Some(format!("{prefix}-{digits}"));
                }
            }
            search_from = after_prefix;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_matching_mangayomi_local_source_files_and_folders() {
        let root = tempfile::tempdir().unwrap();
        let local_dir = root.path().join("local");
        let translated_dir = root.path().join("koharu_translated");
        let custom_dir = root.path().join("custom");
        std::fs::create_dir_all(&local_dir).unwrap();
        std::fs::create_dir_all(&translated_dir).unwrap();
        std::fs::create_dir_all(&custom_dir).unwrap();

        let exact_cbz = local_dir.join("Haikyou Meguri.cbz");
        let suffixed_dir = translated_dir.join("Haikyou Meguri (Koharu)");
        let gallery_cbz = custom_dir.join("nhentai-694266 Some Truncated Title.cbz");
        let unrelated = local_dir.join("Other Manga.cbz");
        let hidden = local_dir.join(".Haikyou Meguri.cbz");

        std::fs::write(&exact_cbz, b"zip").unwrap();
        std::fs::create_dir_all(&suffixed_dir).unwrap();
        std::fs::write(suffixed_dir.join("001.jpg"), b"img").unwrap();
        std::fs::write(&gallery_cbz, b"zip").unwrap();
        std::fs::write(&unrelated, b"keep").unwrap();
        std::fs::write(&hidden, b"keep").unwrap();

        let dirs = vec![
            local_dir.clone(),
            translated_dir.clone(),
            custom_dir.clone(),
        ];
        let matched = find_matching_local_source_in_dirs("Haikyou Meguri", &dirs);
        assert_eq!(matched.len(), 2);
        assert!(matched.contains(&exact_cbz));
        assert!(matched.contains(&suffixed_dir));
        assert!(!matched.contains(&unrelated));
        assert!(!matched.contains(&hidden));

        let gallery_matched =
            find_matching_local_source_in_dirs("nhentai-694266 Full Original Title", &dirs);
        assert_eq!(gallery_matched, vec![gallery_cbz]);
    }

    #[test]
    fn resolves_custom_output_directory_from_mangayomi_config() {
        let root = tempfile::tempdir().unwrap();
        let custom = root.path().join("my_translated");
        std::fs::write(
            root.path().join("koharu_integration.json"),
            serde_json::json!({ "customOutputDirectory": custom.to_string_lossy() }).to_string(),
        )
        .unwrap();

        let dirs = mangayomi_local_source_dirs_from_base(root.path());
        assert!(dirs.contains(&root.path().join("local")));
        assert!(dirs.contains(&root.path().join("koharu_translated")));
        assert!(dirs.contains(&custom));
    }
}

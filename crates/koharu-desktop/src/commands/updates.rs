//! Build metadata, commit/release history checks, full in-app changelogs, and in-app updates.

use std::sync::Arc;

use tauri::{AppHandle, State, ipc::Channel};
use tauri_runtime_cef::CefRuntime;

use super::Result;
use crate::updates::{
    BuildInfo, ChangelogDetails, CommitDetail, CommitInfo, LocalRebuildEvent, LocalUpdateResult,
    ReleaseEntry, RepoKind, UpdateDownloadEvent, UpdateManager, UpdateOverview,
};

/// Returns compile-time version, git commit, branch, and bundle capabilities.
#[tauri::command]
#[specta::specta]
pub fn get_build_info(handle: AppHandle<CefRuntime>) -> BuildInfo {
    crate::updates::current_build_info(&handle)
}

/// Checks fork (`LegendZ69/koharu`) and upstream (`koharu-rs/koharu`) for
/// latest commits, release history, and installable updates.
#[tauri::command]
#[specta::specta]
pub async fn check_updates(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    force: bool,
) -> Result<UpdateOverview> {
    Ok(updates.overview(&handle, force).await?)
}

/// Downloads and installs a release from `repo` (`fork` or `upstream`) by `tag_name`,
/// streaming progress to `on_event`. Returns whether the app should relaunch afterward.
#[tauri::command]
#[specta::specta]
pub async fn install_update(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    repo: RepoKind,
    tag_name: String,
    on_event: Channel<UpdateDownloadEvent>,
) -> Result<bool> {
    Ok(updates.install(&handle, repo, tag_name, on_event).await?)
}

/// Downloads a compatible release installer/archive in-app (for local/unpackaged builds)
/// with streamed progress and SHA-256 verification. Returns the saved file path.
#[tauri::command]
#[specta::specta]
pub async fn download_release_asset(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    repo: RepoKind,
    tag_name: String,
    on_event: Channel<UpdateDownloadEvent>,
) -> Result<String> {
    Ok(updates
        .download_release_asset(&handle, repo, tag_name, on_event)
        .await?)
}

/// Fetches the full in-app changelog between `base_ref` and `head_ref`: intermediate
/// releases, all commits, and changed files with unified diffs.
#[tauri::command]
#[specta::specta]
pub async fn get_update_changelog(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    repo: RepoKind,
    base_ref: Option<String>,
    head_ref: Option<String>,
) -> Result<ChangelogDetails> {
    Ok(updates.changelog(&handle, repo, base_ref, head_ref).await?)
}

/// Fetches a single commit's full message, line stats, and per-file unified diffs in-app.
#[tauri::command]
#[specta::specta]
pub async fn get_commit_detail(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    repo: RepoKind,
    sha: String,
) -> Result<CommitDetail> {
    Ok(updates.commit_detail(&handle, repo, sha).await?)
}

/// Loads additional paginated releases in-app.
#[tauri::command]
#[specta::specta]
pub async fn load_more_releases(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    repo: RepoKind,
    page: u32,
) -> Result<Vec<ReleaseEntry>> {
    Ok(updates.load_more_releases(&handle, repo, page).await?)
}

/// Loads additional paginated commits in-app.
#[tauri::command]
#[specta::specta]
pub async fn load_more_commits(
    updates: State<'_, Arc<UpdateManager>>,
    repo: RepoKind,
    page: u32,
) -> Result<Vec<CommitInfo>> {
    Ok(updates.load_more_commits(repo, page).await?)
}

/// Fetches and fast-forwards or merges the selected remote in a local git checkout.
#[tauri::command]
#[specta::specta]
pub async fn sync_local_repo(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    repo: RepoKind,
) -> Result<LocalUpdateResult> {
    Ok(updates.sync_local_repo(&handle, repo).await?)
}

/// Optionally syncs `repo` in the local checkout and rebuilds/reinstalls the macOS app in-app,
/// streaming build stage updates. Returns whether the app should relaunch afterward.
#[tauri::command]
#[specta::specta]
pub async fn rebuild_local_app(
    handle: AppHandle<CefRuntime>,
    updates: State<'_, Arc<UpdateManager>>,
    repo: Option<RepoKind>,
    on_event: Channel<LocalRebuildEvent>,
) -> Result<bool> {
    Ok(updates.rebuild_local_app(&handle, repo, on_event).await?)
}

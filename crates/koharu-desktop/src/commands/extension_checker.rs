//! Tauri commands for the in-app Extension Checker, Mirror Tracker,
//! Version History, and Updater.

use std::sync::Arc;

use tauri::State;

use super::Result;
use crate::{
    app::App,
    extension_checker::{
        self, BuiltinUpdateResult, CheckerHistorySnapshot, ExtensionActionResult,
        ExtensionCheckerState, ExtensionUpstreamCommit,
    },
};

/// Returns previously saved local extension checker snapshots without hitting the network.
#[tauri::command]
#[specta::specta]
pub fn get_extension_checker_history(app: State<'_, Arc<App>>) -> Vec<CheckerHistorySnapshot> {
    extension_checker::get_cached_history(&app.library.data_dir())
}

/// Fetches EverythingMoe Manga/Manhwa Raws, FMHY #Manga stars, configured Mihon repos,
/// local installed AnymeX extensions, and koharu-rs/extensions commits, recording a snapshot diff.
#[tauri::command]
#[specta::specta]
pub async fn check_extensions(app: State<'_, Arc<App>>) -> Result<ExtensionCheckerState> {
    let data_dir = app.library.data_dir();
    Ok(extension_checker::run_full_check(&data_dir).await?)
}

/// Fetches upstream GitHub commits for koharu-rs/extensions, fmhy/edit (docs/reading.md),
/// and Mihon manga extension repositories.
#[tauri::command]
#[specta::specta]
pub async fn get_extension_upstream_commits() -> Result<Vec<ExtensionUpstreamCommit>> {
    Ok(extension_checker::fetch_all_upstream_commits().await?)
}

/// Fetches the `# Manga` diff lines for an `fmhy/edit` commit touching `docs/reading.md`.
#[tauri::command]
#[specta::specta]
pub async fn get_fmhy_commit_manga_diff(sha: String) -> Result<String> {
    Ok(extension_checker::fetch_fmhy_commit_manga_diff(&sha).await?)
}

/// Runs an install, update, uninstall, update-all, or open action via Better AnymeX
/// (or removes a local JAR on uninstall when Better AnymeX is unavailable).
#[tauri::command]
#[specta::specta]
pub async fn run_anymex_extension_action(
    app: State<'_, Arc<App>>,
    action: String,
    pkg_name: Option<String>,
) -> Result<ExtensionActionResult> {
    let data_dir = app.library.data_dir();
    Ok(extension_checker::trigger_anymex_extension_action(
        &data_dir,
        &action,
        pkg_name.as_deref(),
    )?)
}

/// Updates the pinned `koharu-extensions` revision in the local Cargo.toml workspace
/// to the latest `koharu-rs/extensions` commit so a local rebuild applies it.
#[tauri::command]
#[specta::specta]
pub async fn update_koharu_builtin_extensions() -> Result<BuiltinUpdateResult> {
    Ok(extension_checker::update_koharu_builtin_extensions_rev().await?)
}

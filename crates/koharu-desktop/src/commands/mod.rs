//! The commands the React interface calls.

pub(crate) mod agent;
mod canvas;
#[cfg(debug_assertions)]
mod debug;
mod export;
mod extension_checker;
mod fonts;
mod gallery;
mod hardware;
pub(crate) mod import;
mod keyboard;
mod pages;
mod preferences;
mod processing;
pub(crate) mod project;
mod resources;
mod scene;
mod updates;

use serde::Serialize;
use specta::{
    Type, Types,
    datatype::{DataType, Function},
};
use tauri::ipc::{Invoke, InvokeResponseBody, IpcResponse};
use tauri_runtime_cef::CefRuntime;

/// A command's failure, as its message with its causes.
#[derive(Debug, Serialize, Type)]
#[serde(transparent)]
pub struct Error(String);

impl<E: Into<anyhow::Error>> From<E> for Error {
    fn from(error: E) -> Self {
        Self(format!("{:#}", error.into()))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Bytes a command answers as an `ArrayBuffer`, not a JSON array of numbers.
pub struct Bytes(pub Vec<u8>);

impl Type for Bytes {
    fn definition(_: &mut Types) -> DataType {
        DataType::Reference(specta_typescript::define("ArrayBuffer"))
    }
}

impl IpcResponse for Bytes {
    fn body(self) -> tauri::Result<InvokeResponseBody> {
        Ok(InvokeResponseBody::Raw(self.0))
    }
}

/// Every command the interface invokes.
pub fn handler() -> impl Fn(Invoke<CefRuntime>) -> bool + Send + Sync + 'static {
    tauri::generate_handler![
        project::list_projects,
        project::create,
        project::create_from_import,
        project::open,
        project::new_window,
        project::delete_project,
        project::list_deleted_projects,
        project::undo_delete_project,
        project::purge_deleted_projects,
        project::rename_project,
        project::duplicate_project,
        project::reveal_project,
        project::open_in_mangayomi,
        project::open_in_anymex,
        project::open_paths,
        project::close,
        project::get_open_project,
        pages::get_shown_page,
        pages::show,
        scene::query,
        scene::edit,
        scene::undo,
        scene::redo,
        scene::go_to,
        pages::get_page_thumbnail,
        pages::get_page_image,
        processing::run_pipeline,
        processing::retry_pipeline,
        processing::stop_pipeline,
        processing::unload,
        processing::get_pipeline_events,
        agent::run_agent,
        agent::stop_agent,
        agent::reset_agent,
        preferences::get_preferences,
        preferences::get_default_preferences,
        preferences::save_preferences,
        preferences::get_default_prompts,
        preferences::check_model_capabilities,
        preferences::list_models,
        preferences::refresh_models,
        preferences::list_vendors,
        preferences::set_api_key,
        preferences::sign_in,
        preferences::stop_sign_in,
        preferences::sign_out,
        gallery::list_sites,
        gallery::search_site,
        gallery::browse_site,
        gallery::open_series,
        gallery::get_cover,
        gallery::sign_in_site,
        gallery::sign_out_site,
        gallery::get_account,
        gallery::read_chapter,
        fonts::list_fonts,
        fonts::get_font_preview,
        import::import,
        export::export,
        keyboard::get_keyboard,
        hardware::get_hardware,
        hardware::get_hardware_capabilities,
        canvas::set_viewport,
        canvas::set_tool,
        canvas::set_brush,
        canvas::set_wand,
        canvas::set_stamp,
        canvas::set_colors,
        canvas::set_story,
        canvas::set_original,
        canvas::set_scroll_pages,
        canvas::scroll,
        canvas::set_rulers,
        canvas::set_grid,
        canvas::style_typing,
        canvas::annotate_typing,
        canvas::fit,
        canvas::fit_width,
        canvas::set_zoom,
        canvas::reset_view,
        canvas::select,
        canvas::nudge,
        processing::fill,
        canvas::deselect,
        canvas::set_window_controls_visible,
        canvas::get_system_glass,
        canvas::set_window_glass,
        canvas::set_glass_regions,
        canvas::get_display_hdr,
        canvas::set_hdr_enabled,
        canvas::capture,
        updates::get_build_info,
        updates::check_updates,
        updates::install_update,
        updates::download_release_asset,
        updates::get_update_changelog,
        updates::get_commit_detail,
        updates::load_more_releases,
        updates::load_more_commits,
        updates::sync_local_repo,
        updates::rebuild_local_app,
        extension_checker::get_extension_checker_history,
        extension_checker::check_extensions,
        extension_checker::get_extension_upstream_commits,
        extension_checker::get_fmhy_commit_manga_diff,
        extension_checker::run_anymex_extension_action,
        extension_checker::update_koharu_builtin_extensions,
        resources::get_system_resources,
        #[cfg(debug_assertions)]
        debug::debug_pointer,
    ]
}

/// Every command's signature, for the bindings; the same commands as
/// `handler`'s, but the debug build's own.
pub fn bindings(types: &mut Types) -> Vec<Function> {
    specta::function::collect_functions![
        project::list_projects,
        project::create,
        project::create_from_import,
        project::open,
        project::new_window,
        project::delete_project,
        project::list_deleted_projects,
        project::undo_delete_project,
        project::purge_deleted_projects,
        project::rename_project,
        project::duplicate_project,
        project::reveal_project,
        project::open_in_mangayomi,
        project::open_in_anymex,
        project::open_paths,
        project::close,
        project::get_open_project,
        pages::get_shown_page,
        pages::show,
        scene::query,
        scene::edit,
        scene::undo,
        scene::redo,
        scene::go_to,
        pages::get_page_thumbnail,
        pages::get_page_image,
        processing::run_pipeline,
        processing::retry_pipeline,
        processing::stop_pipeline,
        processing::unload,
        processing::get_pipeline_events,
        agent::run_agent,
        agent::stop_agent,
        agent::reset_agent,
        preferences::get_preferences,
        preferences::get_default_preferences,
        preferences::save_preferences,
        preferences::get_default_prompts,
        preferences::check_model_capabilities,
        preferences::list_models,
        preferences::refresh_models,
        preferences::list_vendors,
        preferences::set_api_key,
        preferences::sign_in,
        preferences::stop_sign_in,
        preferences::sign_out,
        gallery::list_sites,
        gallery::search_site,
        gallery::browse_site,
        gallery::open_series,
        gallery::get_cover,
        gallery::sign_in_site,
        gallery::sign_out_site,
        gallery::get_account,
        gallery::read_chapter,
        fonts::list_fonts,
        fonts::get_font_preview,
        import::import,
        export::export,
        keyboard::get_keyboard,
        hardware::get_hardware,
        hardware::get_hardware_capabilities,
        canvas::set_viewport,
        canvas::set_tool,
        canvas::set_brush,
        canvas::set_wand,
        canvas::set_stamp,
        canvas::set_colors,
        canvas::set_story,
        canvas::set_original,
        canvas::set_scroll_pages,
        canvas::scroll,
        canvas::set_rulers,
        canvas::set_grid,
        canvas::style_typing,
        canvas::annotate_typing,
        canvas::fit,
        canvas::fit_width,
        canvas::set_zoom,
        canvas::reset_view,
        canvas::select,
        canvas::nudge,
        processing::fill,
        canvas::deselect,
        canvas::set_window_controls_visible,
        canvas::get_system_glass,
        canvas::set_window_glass,
        canvas::set_glass_regions,
        canvas::get_display_hdr,
        canvas::set_hdr_enabled,
        updates::get_build_info,
        updates::check_updates,
        updates::install_update,
        updates::download_release_asset,
        updates::get_update_changelog,
        updates::get_commit_detail,
        updates::load_more_releases,
        updates::load_more_commits,
        updates::sync_local_repo,
        updates::rebuild_local_app,
        extension_checker::get_extension_checker_history,
        extension_checker::check_extensions,
        extension_checker::get_extension_upstream_commits,
        extension_checker::get_fmhy_commit_manga_diff,
        extension_checker::run_anymex_extension_action,
        extension_checker::update_koharu_builtin_extensions,
        resources::get_system_resources,
    ](types)
}

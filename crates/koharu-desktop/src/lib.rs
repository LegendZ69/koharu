//! The Koharu app: one window whose React interface renders off-screen in
//! CEF over the native canvas, and the commands the interface calls.

mod app;
mod commands;
mod decoders;
mod events;
mod extension_checker;
mod gallery;
mod library;
mod profile;
mod resources;
mod screen;
mod strip;
mod updates;

use std::{path::PathBuf, sync::Arc};

use anyhow::{Context as _, Result};
use koharu_pipeline::{Pipeline, PipelineConfig};
use koharu_renderer::{Gpu, Renderer};
use tauri::{Manager as _, RunEvent};
use tauri_plugin_log::{Target, TargetKind, log::LevelFilter};
use tauri_plugin_window_state::StateFlags;
use tauri_runtime_cef::{Cef, CefRuntime};

use crate::{app::App, library::Library, resources::ResourceMonitor, updates::UpdateManager};
pub use crate::{commands::bindings, events::bindings as event_bindings};

/// Runs the app, which opens `files` as a double-click or Open With asked.
pub fn run(context: tauri::Context<CefRuntime>, files: Vec<PathBuf>) -> Result<()> {
    // Before anything decodes a page.
    decoders::register();

    // One Tokio runtime: async commands run on the one the pipeline's
    // scheduler runs on.
    tauri::async_runtime::set(tokio::runtime::Handle::current());

    // Beside the store in Koharu's root, and in the app's local data folder
    // otherwise, which is a per-user install's folder too. That is Tauri's
    // `app_local_data_dir`, which needs the app this builds.
    let data = match koharu_runtime::root() {
        Some(folder) => folder.to_path_buf(),
        None => dirs::data_local_dir()
            .context("the user's local data folder is unknown")?
            .join(&context.config().identifier),
    };
    if context.config().identifier == "Koharu.Better"
        && let Some(parent) = data.parent()
    {
        let legacy_gcp = parent.join("Koharu.Better.GCP");
        if legacy_gcp.is_dir()
            && let Err(error) = migrate_gcp_data_dir(&legacy_gcp, &data)
        {
            tracing::warn!("failed to migrate Koharu.Better.GCP data: {error:#}");
        }
    }
    let library = Library::new(data.join("projects"))?;

    // The process's, which the pipeline draws a painted area's page with.
    let renderer = Renderer::get().clone();
    // The window composites with it from its first frame.
    let gpu = Gpu::get()?;
    let adapter = gpu.adapter.get_info();
    // CEF hands its frames over as GPU textures where Koharu's GPU can take
    // them, and copies them through memory everywhere else.
    let sharing = screen::sharing(&gpu);
    let shared = sharing.is_some();
    tracing::info!(
        "CEF's frames: {} on {} ({})",
        if shared { "shared textures" } else { "copied" },
        adapter.name,
        adapter.backend
    );

    let resources = Arc::new(ResourceMonitor::new());
    let pipeline = Pipeline::with_sampler(
        koharu_config::get::<PipelineConfig>()?,
        resources.sampler(),
    );
    let app = Arc::new(App::new(library, renderer, pipeline, resources));
    app.set_graphics(Arc::clone(&gpu), shared);

    let cef = Cef::default()
        .with_settings(|settings| {
            // Lets the main webview render off-screen; a process-wide setting.
            settings.windowless_rendering_enabled = 1;
            // The macOS keychain item holding the cookies' key. Every Chromium
            // app shares the default one, and macOS asks for the user's
            // password when another app made it.
            settings.keychain_service_name = "Koharu Safe Storage".into();
            settings.keychain_account_name = "Koharu".into();
        })
        .on_window_event({
            let app = Arc::clone(&app);
            move |label, _, window, event| screen::on_window_event(&app, label, window, event)
        })
        // A second launch on this profile, which CEF ends before any plugin runs.
        .on_relaunch({
            let app = Arc::clone(&app);
            move |args, directory| {
                app.opened(args.iter().map(|arg| directory.join(arg)));
                app.bring_forward();
            }
        });
    // Koharu's off-screen browser UI never plays audio; muting Chromium avoids
    // opening CoreAudio streams or triggering macOS speaker-amp wake/sleep pops.
    let cef = cef.command_line_arg("mute-audio", None::<&str>);
    // A shared texture opens only on the GPU that made it.
    let cef = match sharing.flatten() {
        Some(luid) => cef.command_line_arg("use-adapter-luid", Some(luid)),
        None => cef,
    };
    #[cfg(debug_assertions)]
    let cef = cef
        .remote_debugging(tauri_runtime_cef::RemoteDebugging::Port {
            port: 4000,
            allowed_origins: Vec::new(),
        })
        // A profile apart from the installed app's, which pins remote
        // debugging off in its local state on every launch.
        .root_cache_path(
            dirs::cache_dir()
                .context("the user's cache directory is unknown")?
                .join(&context.config().identifier)
                .join("cef-debug"),
        );

    tauri::Builder::<CefRuntime>::new()
        .runtime(cef)
        .plugin(
            tauri_plugin_log::Builder::new()
                .level(LevelFilter::Info)
                .level_for("tauri::manager", LevelFilter::Warn)
                .level_for("cef", LevelFilter::Warn)
                .max_file_size(1_000_000)
                .targets([Target::new(TargetKind::LogDir { file_name: None })])
                .build(),
        )
        // Another build of Koharu, on another CEF profile.
        .plugin(tauri_plugin_single_instance::init(|tauri, _, _| {
            tauri.state::<Arc<App>>().bring_forward()
        }))
        .plugin(
            tauri_plugin_window_state::Builder::default()
                // Sign-in windows open anew each time.
                .with_filter(|label| label == screen::MAIN)
                .with_state_flags(
                    StateFlags::SIZE
                        | StateFlags::POSITION
                        | StateFlags::MAXIMIZED
                        | StateFlags::FULLSCREEN,
                )
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(app)
        .manage(Arc::new(UpdateManager::new()))
        .invoke_handler(commands::handler())
        .setup(move |tauri| {
            tauri.manage(gallery::client(tauri.handle().clone())?);
            let app = tauri.state::<Arc<App>>();
            app.start(tauri.handle().clone());
            let main_screen = app.screen(screen::MAIN);
            screen::open(tauri.handle(), &main_screen, gpu, shared)?;
            // After the window opens, as the canvas shows a project only then.
            app.opened(files);
            Ok(())
        })
        .build(context)?
        .run(|tauri, event| {
            match event {
                // macOS hands a double-clicked or Open With file to the
                // running app, at launch too, rather than as an argument.
                RunEvent::Opened { urls } => tauri
                    .state::<Arc<App>>()
                    .opened(urls.iter().filter_map(|url| url.to_file_path().ok())),
                RunEvent::Exit => tauri.state::<Arc<App>>().shutdown(),
                _ => {}
            }
        });
    Ok(())
}

/// Migrates projects and JSON metadata from a legacy `Koharu.Better.GCP` data
/// directory into `Koharu.Better`, preserving any files already present in `dst`.
pub fn migrate_gcp_data_dir(src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
    if !src.is_dir() || src == dst {
        return Ok(());
    }
    fs_err::create_dir_all(dst)?;

    // 1. Migrate projects/ (.khr files with -wal/-shm sidecars, plus any .khrproj folders).
    let src_projects = src.join("projects");
    if src_projects.is_dir() {
        let dst_projects = dst.join("projects");
        fs_err::create_dir_all(&dst_projects)?;
        for entry in fs_err::read_dir(&src_projects)? {
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') || name.ends_with(".khr-wal") || name.ends_with(".khr-shm") {
                continue;
            }
            let target = dst_projects.join(name);
            if target.exists() {
                continue;
            }
            if path.is_file() && name.ends_with(".khr") {
                move_entry(&path, &target)?;
                for suffix in ["-wal", "-shm"] {
                    let sidecar_src = src_projects.join(format!("{name}{suffix}"));
                    if sidecar_src.is_file() {
                        let sidecar_dst = dst_projects.join(format!("{name}{suffix}"));
                        let _ = move_entry(&sidecar_src, &sidecar_dst);
                    }
                }
            } else if path.is_dir() && name.ends_with(".khrproj") {
                move_entry(&path, &target)?;
            }
        }
    }

    // 2. Migrate legacy-khrproj/ backups.
    let src_legacy = src.join("legacy-khrproj");
    if src_legacy.is_dir() {
        let dst_legacy = dst.join("legacy-khrproj");
        fs_err::create_dir_all(&dst_legacy)?;
        for entry in fs_err::read_dir(&src_legacy)? {
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            let Some(name) = path.file_name() else {
                continue;
            };
            let target = dst_legacy.join(name);
            if !target.exists() {
                let _ = move_entry(&path, &target);
            }
        }
    }

    // 3. Merge JSON metadata trackers, rewriting Koharu.Better.GCP paths to Koharu.Better.
    let src_prefix = src.to_string_lossy().into_owned();
    let dst_prefix = dst.to_string_lossy().into_owned();
    for file_name in [
        "last-pages.json",
        "last-read-state.json",
        "exports.json",
        "last-runs.json",
        "run-settings.json",
    ] {
        let src_file = src.join(file_name);
        if !src_file.is_file() {
            continue;
        }
        let dst_file = dst.join(file_name);
        let _ = merge_json_tracker(&src_file, &dst_file, &src_prefix, &dst_prefix);
    }

    // 4. Copy window state only if missing.
    let src_win = src.join(".window-state.json");
    let dst_win = dst.join(".window-state.json");
    if src_win.is_file() && !dst_win.exists() {
        let _ = fs_err::copy(&src_win, &dst_win);
    }

    Ok(())
}

pub(crate) fn move_entry(src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
    if fs_err::rename(src, dst).is_ok() {
        return Ok(());
    }
    if src.is_dir() {
        copy_dir_recursive(src, dst)?;
        fs_err::remove_dir_all(src)?;
    } else {
        fs_err::copy(src, dst)?;
        fs_err::remove_file(src)?;
    }
    Ok(())
}

fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
    fs_err::create_dir_all(dst)?;
    for entry in fs_err::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else {
            fs_err::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn merge_json_tracker(
    src_file: &std::path::Path,
    dst_file: &std::path::Path,
    src_prefix: &str,
    dst_prefix: &str,
) -> Result<()> {
    let Ok(src_raw) = fs_err::read_to_string(src_file) else {
        return Ok(());
    };
    let Ok(serde_json::Value::Object(src_map)) = serde_json::from_str(&src_raw) else {
        return Ok(());
    };
    let mut dst_map = dst_file
        .is_file()
        .then(|| fs_err::read_to_string(dst_file).ok())
        .flatten()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|val| match val {
            serde_json::Value::Object(map) => Some(map),
            _ => None,
        })
        .unwrap_or_default();

    let src_newer = match (
        src_file.metadata().and_then(|m| m.modified()).ok(),
        dst_file.metadata().and_then(|m| m.modified()).ok(),
    ) {
        (Some(s), Some(d)) => s > d,
        (Some(_), None) => true,
        _ => false,
    };

    let mut changed = !dst_file.exists();
    for (key, value) in src_map {
        let rewritten = if key.starts_with(src_prefix) {
            format!("{dst_prefix}{}", &key[src_prefix.len()..])
        } else {
            key
        };
        if src_newer || !dst_map.contains_key(&rewritten) {
            dst_map.insert(rewritten, value);
            changed = true;
        }
    }

    if changed {
        let tmp = dst_file.with_extension("json.tmp");
        fs_err::write(&tmp, serde_json::to_vec_pretty(&dst_map)?)?;
        fs_err::rename(&tmp, dst_file)?;
    }
    Ok(())
}

#[cfg(test)]
mod migration_tests {
    use super::*;

    #[test]
    fn migrates_gcp_projects_and_rewrites_tracker_paths() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("Koharu.Better.GCP");
        let dst = dir.path().join("Koharu.Better");
        fs_err::create_dir_all(src.join("projects"))?;
        fs_err::write(src.join("projects/Manga.khr"), b"sqlite")?;
        fs_err::write(src.join("projects/Manga.khr-wal"), b"wal")?;
        let src_key = src.join("projects/Manga.khr").to_string_lossy().into_owned();
        let expected_key = dst.join("projects/Manga.khr").to_string_lossy().into_owned();
        fs_err::write(
            src.join("last-pages.json"),
            serde_json::to_vec(&serde_json::json!({ src_key: "page-42" }))?,
        )?;

        migrate_gcp_data_dir(&src, &dst)?;

        assert!(dst.join("projects/Manga.khr").is_file());
        assert!(dst.join("projects/Manga.khr-wal").is_file());
        let merged: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&fs_err::read_to_string(dst.join("last-pages.json"))?)?;
        assert_eq!(merged.get(&expected_key), Some(&serde_json::json!("page-42")));
        Ok(())
    }
}

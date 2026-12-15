//! The Koharu app: one window whose React interface renders off-screen in
//! CEF over the native canvas, and the commands the interface calls.

mod app;
mod commands;
mod decoders;
mod events;
mod gallery;
mod legacy;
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
use sentry::protocol::GpuContext;
use tauri::{Manager as _, RunEvent};
use tauri_plugin_log::{Target, TargetKind, log::LevelFilter};
use tauri_plugin_window_state::StateFlags;
use tauri_runtime_cef::{Cef, CefRuntime};

use crate::{app::App, library::Library, resources::ResourceMonitor, updates::UpdateManager};
pub use crate::{commands::bindings, events::bindings as event_bindings};

/// Migrates any legacy `.khrproj` folders inside `projects_root` to `.khr` files
/// (archiving converted folders into a sibling `legacy-khrproj/` backup folder).
pub fn migrate_legacy_projects(projects_root: impl Into<PathBuf>) -> Result<usize> {
    let root = projects_root.into();
    fs_err::create_dir_all(&root)?;
    let config: koharu_renderer::RendererConfig = koharu_config::get().unwrap_or_default();
    let mut meta = koharu_scene::Meta::default();
    for (kernel, faces) in config.styles {
        meta.styles.insert(kernel, faces.into_iter().collect());
    }
    Ok(legacy::migrate_directory(&root, &meta))
}

/// Converts a single legacy `.khrproj` folder into a `.khr` file at `dest_khr`.
pub fn convert_legacy_project(
    legacy_dir: &std::path::Path,
    dest_khr: &std::path::Path,
) -> Result<()> {
    let config: koharu_renderer::RendererConfig = koharu_config::get().unwrap_or_default();
    let mut meta = koharu_scene::Meta::default();
    for (kernel, faces) in config.styles {
        meta.styles.insert(kernel, faces.into_iter().collect());
    }
    legacy::convert_legacy_project(legacy_dir, dest_khr, meta)
}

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
    koharu_sentry::set_context(
        "gpu",
        GpuContext {
            name: adapter.name,
            id: Some(format!("{:#06x}", adapter.device)),
            vendor_id: Some(format!("{:#06x}", adapter.vendor)),
            api_type: Some(adapter.backend.to_string()),
            driver_version: Some(adapter.driver_info).filter(|version| !version.is_empty()),
            ..Default::default()
        },
    );

    let resources = Arc::new(ResourceMonitor::new());
    let pipeline = Pipeline::with_sampler(
        koharu_config::get::<PipelineConfig>()?,
        resources.sampler(),
    );
    let app = Arc::new(App::new(library, renderer, pipeline, resources));
    app.set_graphics(Arc::clone(&gpu), shared);
    koharu_sentry::set_screenshot({
        let app = Arc::clone(&app);
        move || app.screenshot()
    });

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
        .plugin(koharu_sentry::plugin())
        .on_web_content_process_terminate(koharu_sentry::web_content_process_terminated)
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
                RunEvent::Exit => tauri.state::<Arc<App>>().let_go_of_clipboard(),
                _ => {}
            }
        });
    Ok(())
}

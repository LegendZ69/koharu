#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(target_os = "windows")]
mod elevation;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod mallinfo;

use std::{io::IsTerminal as _, path::PathBuf};

use clap::Parser as _;
use koharu::panic;
use tracing_subscriber::layer::SubscriberExt as _;

#[derive(clap::Parser)]
#[command(version, about)]
struct Cli {
    /// Project files to open, and images, comic archives, and PDFs to import.
    files: Vec<PathBuf>,
    /// Marks the launch an elevated Koharu handed to Explorer on Windows.
    #[arg(long, hide = true)]
    de_elevated: bool,
}

#[tauri_runtime_cef::cef_entry_point]
fn main() {
    #[cfg(target_os = "windows")]
    {
        // SAFETY: This only requests the existing parent console. It does not allocate one.
        let _ = unsafe {
            windows::Win32::System::Console::AttachConsole(
                windows::Win32::System::Console::ATTACH_PARENT_PROCESS,
            )
        };
    }

    let cli = Cli::parse();
    #[cfg(target_os = "windows")]
    if elevation::hand_off(cli.de_elevated) {
        return;
    }
    panic::install();
    tracing::subscriber::set_global_default(
        tracing_subscriber::registry()
            .with(
                tracing_subscriber::filter::EnvFilter::builder()
                    .with_default_directive(tracing::Level::INFO.into())
                    .from_env_lossy()
                    // The `cef` crate's texture importer logs every frame.
                    .add_directive("cef=warn".parse().expect("the directive parses")),
            )
            .with(
                tracing_subscriber::fmt::layer()
                    .with_writer(std::io::stderr)
                    .with_ansi(std::io::stderr().is_terminal()),
            ),
    )
    .expect("failed to set the global tracing subscriber");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to start the async runtime");
    let _runtime = runtime.enter();
    koharu_desktop::run(tauri::generate_context!(), cli.files)
        .expect("failed to run the desktop application");
}

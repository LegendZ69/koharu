//! Live system resources command (CPU, RAM, GPU/VRAM, loaded models).

use std::sync::Arc;

use tauri::State;

use crate::{app::App, resources::SystemResources};

/// Returns the latest sampled system resources snapshot (CPU, RAM, GPU/VRAM, loaded models).
#[tauri::command]
#[specta::specta]
pub fn get_system_resources(app: State<'_, Arc<App>>) -> SystemResources {
    app.system_resources()
}

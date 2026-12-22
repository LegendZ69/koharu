//! The machine's GPUs and hardware capabilities, as Settings → Hardware and
//! the page rail show them.

use koharu_runtime::{Gpu, HardwareCapabilities};

/// Every GPU the runtime found, best first, once it started on the selected
/// GPU (or best by default), which it does as Koharu launches, or failed to.
#[tauri::command]
#[specta::specta]
pub async fn get_hardware() -> Vec<Gpu> {
    koharu_runtime::hardware().await
}

/// CPU core counts, upstream defaults, and process-startup hardware state.
#[tauri::command]
#[specta::specta]
pub fn get_hardware_capabilities() -> HardwareCapabilities {
    koharu_runtime::capabilities()
}

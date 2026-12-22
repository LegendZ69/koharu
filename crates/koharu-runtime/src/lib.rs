//! Gets Koharu ready to run models on this machine's GPU.

mod awake;
mod config;
mod device;
mod hardware;
mod huggingface;
mod packages;
mod store;
mod transfer;
mod turn;

use std::{
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::LazyLock,
};

use anyhow::Context;
use tokio::sync::OnceCell;

pub use awake::{Awake, keep_awake};
pub use config::{
    DEFAULT_MAX_IN_FLIGHT_PAGES, DEFAULT_MODEL_KEEP_ALIVE_SECS, HardwareCapabilities,
    HardwareConfig, capabilities, default_llm_threads, hardware_config, logical_cores,
    physical_cores, record_startup_hardware,
};
pub use device::{Backend, Device, Memory};
pub use hardware::{Gpu, Reason, Status};
pub use huggingface::Repository;
pub use transfer::{State, Transfer, transfers};
pub use turn::{Library, Turn};

/// Koharu's root: the folder setup put it in, in Windows release builds, where
/// this user can write it, which a per-machine install's, under Program Files,
/// isn't. The store goes in it, and the app's projects beside the store.
pub fn root() -> Option<&'static Path> {
    static ROOT: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
        if !cfg!(all(windows, not(debug_assertions))) {
            return None;
        }
        let executable = std::env::current_exe().expect("Koharu knows where its executable is");
        let folder = executable.parent().expect("an executable is in a folder");
        match tempfile::tempfile_in(folder) {
            Err(error) if error.kind() == ErrorKind::PermissionDenied => None,
            _ => Some(folder.to_owned()),
        }
    });
    ROOT.as_deref()
}

static DEVICE: OnceCell<Device> = OnceCell::const_new();

/// The device name currently initialized (or selected to initialize on).
#[must_use]
pub fn active_device_name() -> Option<String> {
    if let Some(device) = DEVICE.get() {
        return Some(device.name.clone());
    }
    let preferred = hardware_config().device;
    hardware::select(preferred.as_deref()).map(|gpu| gpu.device.name.clone())
}

/// Where every model runs: the user-selected GPU (or the best GPU by default),
/// once what it needs is downloaded and loaded. Every caller shares that start,
/// and a failed one is tried again on the next call.
pub async fn device() -> anyhow::Result<&'static Device> {
    DEVICE
        .get_or_try_init(|| async {
            let preferred = hardware_config().device;
            let gpu = hardware::select(preferred.as_deref()).context("GPU is not available")?;
            let device = packages::start(&gpu.device)
                .await
                .with_context(|| format!("{} can't be used", gpu.device.description))?;
            tracing::info!("models run on {}", device.description);
            Ok(device)
        })
        .await
}

/// Every GPU the probes found, best first, once the runtime started on the
/// selected GPU or failed to: that one running or failed, then the rest, usable
/// or not. A failed start is tried again, as `device` tries it.
pub async fn hardware() -> Vec<Gpu> {
    let start = device().await;
    let mut gpus = hardware::gpus().to_vec();
    let target_name = match &start {
        Ok(device) => Some(device.name.clone()),
        Err(_) => {
            let preferred = hardware_config().device;
            hardware::select(preferred.as_deref()).map(|gpu| gpu.device.name.clone())
        }
    };
    if let Some(target_name) = target_name
        && let Some(selected) = gpus
            .iter_mut()
            .find(|gpu| gpu.status == Status::Usable && gpu.device.name == target_name)
    {
        selected.status = match start {
            Ok(device) => {
                selected.device = device.clone();
                Status::Running {
                    memory: device.memory(),
                }
            }
            Err(error) => Status::Failed {
                error: format!("{error:#}"),
            },
        };
    }
    gpus
}

/// Physical performance CPU cores on this machine: `hw.perflevel0.physicalcpu`
/// on Apple Silicon Macs (excluding efficiency cores, which add heat and
/// degrade throughput when mixed with P-cores in parallel pools), falling back
/// to physical or logical CPU count elsewhere.
pub fn performance_cores() -> usize {
    static CORES: LazyLock<usize> = LazyLock::new(|| {
        #[cfg(target_os = "macos")]
        {
            if let Some(count) = macos_sysctl_u32(c"hw.perflevel0.physicalcpu")
                .or_else(|| macos_sysctl_u32(c"hw.physicalcpu"))
                .filter(|&n| n > 0)
            {
                return count as usize;
            }
        }
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    });
    *CORES
}

#[cfg(target_os = "macos")]
fn macos_sysctl_u32(name: &std::ffi::CStr) -> Option<u32> {
    let mut value: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    // SAFETY: `sysctlbyname` writes at most `size` bytes into `value`.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u32).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && size == std::mem::size_of::<u32>()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn performance_cores_is_positive_and_bounded() {
        let perf = performance_cores();
        let total = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        assert!(perf >= 1 && perf <= total);
    }
}

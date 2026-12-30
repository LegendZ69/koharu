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

/// Lowers the current thread to macOS `QOS_CLASS_UTILITY` so background ML and
/// image-processing threads do not contend with interactive UI, `coreaudiod`,
/// or media playback, and avoid abrupt all-core power/frequency spikes.
pub fn set_utility_qos() {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `pthread_set_qos_class_self_np` only adjusts the calling
        // thread's scheduling QoS class and accepts any valid `qos_class_t`.
        unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0);
        }
    }
}

/// Raises the current thread to macOS `QOS_CLASS_USER_INITIATED` for short
/// interactive user-triggered turns.
pub fn set_user_initiated_qos() {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `pthread_set_qos_class_self_np` only adjusts the calling
        // thread's scheduling QoS class.
        unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
        }
    }
}

/// RAII guard that temporarily sets the calling thread to `QOS_CLASS_UTILITY`
/// on macOS and restores its previous QoS class on drop (for shared pools such
/// as Tokio blocking workers).
pub struct UtilityQosGuard {
    #[cfg(target_os = "macos")]
    previous: Option<(libc::qos_class_t, libc::c_int)>,
}

impl Drop for UtilityQosGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some((qos, rel)) = self.previous {
            unsafe {
                libc::pthread_set_qos_class_self_np(qos, rel);
            }
        }
    }
}

/// Enters `QOS_CLASS_UTILITY` on macOS until the returned guard drops.
#[must_use]
pub fn enter_utility_qos() -> UtilityQosGuard {
    #[cfg(target_os = "macos")]
    {
        let mut qos = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut rel: libc::c_int = 0;
        let rc =
            unsafe { libc::pthread_get_qos_class_np(libc::pthread_self(), &mut qos, &mut rel) };
        let previous = (rc == 0).then_some((qos, rel));
        unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0);
        }
        UtilityQosGuard { previous }
    }
    #[cfg(not(target_os = "macos"))]
    {
        UtilityQosGuard {}
    }
}

/// Runs `f` inside an Objective-C `@autoreleasepool` on macOS so long-lived
/// worker threads release temporary Metal/MPS/Foundation objects immediately
/// rather than accumulating them until thread exit.
pub fn with_autorelease_pool<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "macos")]
    {
        objc2::rc::autoreleasepool(|_| f())
    }
    #[cfg(not(target_os = "macos"))]
    {
        f()
    }
}

/// Whether macOS is currently reporting elevated VM memory pressure (Warning or
/// Critical, `kern.memorystatus_vm_pressure_level >= 2`), which triggers swap
/// and compressor latency spikes that cause CoreAudio buffer underruns.
#[must_use]
pub fn memory_pressure_elevated() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_sysctl_u32(c"kern.memorystatus_vm_pressure_level").is_some_and(|level| level >= 2)
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Returns `(current_allocated_bytes, recommended_max_working_set_bytes)` for
/// the default Metal device on macOS, if available.
#[must_use]
pub fn metal_memory_usage() -> Option<(u64, u64)> {
    #[cfg(target_os = "macos")]
    {
        use objc2_metal::MTLDevice as _;

        struct CachedMetalDevice(
            objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
        );
        // SAFETY: Apple documents `MTLDevice` as thread-safe across queues and threads.
        unsafe impl Send for CachedMetalDevice {}
        unsafe impl Sync for CachedMetalDevice {}

        static DEVICE: std::sync::OnceLock<Option<CachedMetalDevice>> = std::sync::OnceLock::new();
        let CachedMetalDevice(device) = DEVICE
            .get_or_init(|| objc2_metal::MTLCreateSystemDefaultDevice().map(CachedMetalDevice))
            .as_ref()?;
        Some((
            device.currentAllocatedSize() as u64,
            device.recommendedMaxWorkingSetSize(),
        ))
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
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

    #[test]
    fn qos_guard_and_autorelease_pool_round_trip() {
        let value = with_autorelease_pool(|| {
            let _guard = enter_utility_qos();
            42
        });
        assert_eq!(value, 42);
        #[cfg(target_os = "macos")]
        {
            let (_used, budget) = metal_memory_usage().expect("Apple Silicon Metal device");
            assert!(budget > 0);
        }
    }
}

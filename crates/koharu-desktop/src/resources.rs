//! Detailed live system resource telemetry: process + helper CPU and RAM,
//! whole-system CPU and RAM, GPU utilization and VRAM (Metal + IOKit on macOS,
//! DXGI + NVML on Windows, NVML + DRM sysfs on Linux, wgpu fallback), and
//! loaded ML models.

use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use koharu_pipeline::ResourceSample;
use koharu_renderer::Gpu;
use parking_lot::RwLock;
use serde::Serialize;
use specta::Type;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, System};

#[derive(Clone, Debug, Default, Serialize, Type)]
pub struct DeviceResources {
    pub name: String,
    pub backend: String,
    pub selected: bool,
    pub unified_memory: bool,
    /// GPU memory allocated by this process (e.g. Metal `currentAllocatedSize`), when known.
    pub process_memory_used_bytes: Option<u64>,
    /// Total GPU / VRAM currently in use.
    pub memory_used_bytes: Option<u64>,
    /// Total GPU VRAM or recommended working set budget.
    pub memory_budget_bytes: Option<u64>,
    /// Overall GPU device utilization (0..100), when known.
    pub utilization_percent: Option<f32>,
    /// Renderer / compute utilization (Apple Silicon IOKit), when known.
    pub renderer_utilization_percent: Option<f32>,
    /// Tiler utilization (Apple Silicon IOKit), when known.
    pub tiler_utilization_percent: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Type)]
pub struct LoadedModelInfo {
    pub stage: String,
    pub name: String,
    pub device: String,
}

#[derive(Clone, Debug, Default, Serialize, Type)]
pub struct SystemResources {
    /// Combined Koharu + helper CPU utilization (0..100 normalized by core count).
    pub process_cpu_percent: f32,
    /// Whole-system CPU utilization (0..100).
    pub system_cpu_percent: f32,
    pub cpu_cores: u32,
    /// Combined Koharu + helper memory usage in bytes.
    pub process_memory_bytes: u64,
    /// Main Koharu process memory footprint in bytes.
    pub main_process_memory_bytes: u64,
    /// Count of running helper child processes (e.g. CEF helpers).
    pub helper_process_count: u32,
    pub system_memory_used_bytes: u64,
    pub system_memory_total_bytes: u64,
    pub system_memory_available_bytes: u64,
    pub devices: Vec<DeviceResources>,
    pub loaded_models: Vec<LoadedModelInfo>,
    pub updated_at_ms: u64,
}

impl SystemResources {
    pub fn as_sample(&self) -> ResourceSample {
        let primary_vram = self
            .devices
            .iter()
            .find(|d| d.selected)
            .or_else(|| self.devices.first())
            .and_then(|d| d.process_memory_used_bytes.or(d.memory_used_bytes));
        ResourceSample {
            cpu_percent: Some(self.process_cpu_percent),
            ram_bytes: Some(self.process_memory_bytes),
            vram_bytes: primary_vram,
        }
    }

    /// Whether two snapshots display the same coarse metrics in the UI,
    /// avoiding redundant idle IPC/CEF repaints when nothing visible changed.
    pub fn visually_equal(&self, other: &Self) -> bool {
        const MB16: u64 = 16 * 1024 * 1024;
        self.process_cpu_percent.round() as i32 == other.process_cpu_percent.round() as i32
            && self.system_cpu_percent.round() as i32 == other.system_cpu_percent.round() as i32
            && self.process_memory_bytes / MB16 == other.process_memory_bytes / MB16
            && self.helper_process_count == other.helper_process_count
            && self.loaded_models == other.loaded_models
            && self.devices.len() == other.devices.len()
            && self.devices.iter().zip(&other.devices).all(|(a, b)| {
                a.name == b.name
                    && a.utilization_percent.map(|v| v.round() as i32)
                        == b.utilization_percent.map(|v| v.round() as i32)
                    && a.memory_used_bytes.map(|v| v / MB16)
                        == b.memory_used_bytes.map(|v| v / MB16)
                    && a.process_memory_used_bytes.map(|v| v / MB16)
                        == b.process_memory_used_bytes.map(|v| v / MB16)
            })
    }
}

/// Thread-safe holder for the latest sampled [`SystemResources`], paired with
/// a [`Collector`] that updates it periodically on a background blocking thread.
pub struct ResourceMonitor {
    latest: Arc<RwLock<SystemResources>>,
}

impl ResourceMonitor {
    pub fn new() -> Self {
        Self {
            latest: Arc::new(RwLock::new(SystemResources::default())),
        }
    }

    pub fn snapshot(&self) -> SystemResources {
        self.latest.read().clone()
    }

    pub fn sampler(&self) -> Arc<dyn Fn() -> ResourceSample + Send + Sync> {
        let latest = Arc::clone(&self.latest);
        Arc::new(move || latest.read().as_sample())
    }

    pub fn update(&self, snapshot: SystemResources) {
        *self.latest.write() = snapshot;
    }
}

/// How often to scan the OS process table to discover new helper children;
/// between scans only the known Koharu process tree is refreshed.
const TREE_SCAN_INTERVAL: Duration = Duration::from_secs(60);

pub struct Collector {
    system: System,
    self_pid: Pid,
    tracked_pids: Vec<Pid>,
    last_tree_scan: Option<Instant>,
    fallback_adapter: Option<(String, String)>,
}

impl Collector {
    pub fn new() -> Self {
        let mut system = System::new();
        system.refresh_cpu_specifics(CpuRefreshKind::nothing().with_cpu_usage());
        system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        let self_pid = Pid::from_u32(std::process::id());
        let fallback_adapter = Gpu::get().ok().map(|gpu| {
            let info = gpu.adapter.get_info();
            (info.name, info.backend.to_string())
        });
        Self {
            system,
            self_pid,
            tracked_pids: vec![self_pid],
            last_tree_scan: None,
            fallback_adapter,
        }
    }

    pub fn collect(&mut self, loaded_models: Vec<LoadedModelInfo>) -> SystemResources {
        self.system
            .refresh_cpu_specifics(CpuRefreshKind::nothing().with_cpu_usage());
        self.system
            .refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());

        let rescan = self
            .last_tree_scan
            .is_none_or(|at| at.elapsed() >= TREE_SCAN_INTERVAL);
        if rescan {
            // Discover child PIDs using minimal process metadata (no CPU or
            // memory Mach/proc syscalls on hundreds of unrelated OS processes),
            // then refresh CPU and memory strictly for Koharu's own tree.
            self.system.refresh_processes_specifics(
                ProcessesToUpdate::All,
                true,
                ProcessRefreshKind::nothing(),
            );
            // Collect self + all descendant processes (CEF renderer/GPU/utility helpers).
            let mut tree = HashSet::new();
            tree.insert(self.self_pid);
            let mut expanded = true;
            while expanded {
                expanded = false;
                for (&pid, proc_) in self.system.processes() {
                    if !tree.contains(&pid)
                        && proc_.parent().is_some_and(|parent| tree.contains(&parent))
                    {
                        tree.insert(pid);
                        expanded = true;
                    }
                }
            }
            self.tracked_pids = tree.into_iter().collect();
            self.last_tree_scan = Some(Instant::now());
        }
        self.system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&self.tracked_pids),
            true,
            ProcessRefreshKind::nothing().with_cpu().with_memory(),
        );
        self.tracked_pids
            .retain(|pid| *pid == self.self_pid || self.system.process(*pid).is_some());

        let cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or_else(|_| self.system.cpus().len().max(1) as u32)
            .max(1);

        let mut total_cpu = 0.0f32;
        let mut total_mem = 0u64;
        let mut main_mem = 0u64;
        for &pid in &self.tracked_pids {
            if let Some(proc_) = self.system.process(pid) {
                total_cpu += proc_.cpu_usage();
                let mem = if pid == self.self_pid {
                    macos_phys_footprint().unwrap_or_else(|| proc_.memory())
                } else {
                    proc_.memory()
                };
                if pid == self.self_pid {
                    main_mem = mem;
                }
                total_mem = total_mem.saturating_add(mem);
            }
        }
        let process_cpu_percent = (total_cpu / cores as f32).clamp(0.0, 100.0);
        let system_cpu_percent = self.system.global_cpu_usage().clamp(0.0, 100.0);
        let helper_process_count = self.tracked_pids.len().saturating_sub(1) as u32;

        let system_memory_total_bytes = self.system.total_memory();
        let system_memory_used_bytes = self.system.used_memory();
        let system_memory_available_bytes = self.system.available_memory();

        let mut devices = collect_gpu_devices();
        if devices.is_empty()
            && let Some((name, backend)) = &self.fallback_adapter
        {
            devices.push(DeviceResources {
                name: name.clone(),
                backend: backend.clone(),
                selected: true,
                ..Default::default()
            });
        }

        let updated_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);

        SystemResources {
            process_cpu_percent,
            system_cpu_percent,
            cpu_cores: cores,
            process_memory_bytes: total_mem,
            main_process_memory_bytes: main_mem,
            helper_process_count,
            system_memory_used_bytes,
            system_memory_total_bytes,
            system_memory_available_bytes,
            devices,
            loaded_models,
            updated_at_ms,
        }
    }
}

#[cfg(target_os = "macos")]
fn macos_phys_footprint() -> Option<u64> {
    use std::mem::MaybeUninit;

    unsafe {
        let mut usage = MaybeUninit::<libc::rusage_info_v2>::zeroed();
        let ret = libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            libc::RUSAGE_INFO_V2,
            usage.as_mut_ptr().cast(),
        );
        if ret == 0 {
            let usage = usage.assume_init();
            if usage.ri_phys_footprint > 0 {
                return Some(usage.ri_phys_footprint);
            }
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn macos_phys_footprint() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
struct CachedMetalDevice(
    objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
);

// SAFETY: Apple documents `MTLDevice` as thread-safe across queues and threads.
#[cfg(target_os = "macos")]
unsafe impl Send for CachedMetalDevice {}
#[cfg(target_os = "macos")]
unsafe impl Sync for CachedMetalDevice {}

#[cfg(target_os = "macos")]
fn default_metal_device() -> Option<&'static CachedMetalDevice> {
    static DEVICE: OnceLock<Option<CachedMetalDevice>> = OnceLock::new();
    DEVICE
        .get_or_init(|| objc2_metal::MTLCreateSystemDefaultDevice().map(CachedMetalDevice))
        .as_ref()
}

#[cfg(target_os = "macos")]
fn collect_gpu_devices() -> Vec<DeviceResources> {
    use objc2_metal::MTLDevice as _;

    let mut devices = Vec::new();
    let iokit = read_iokit_accelerator_stats();

    if let Some(CachedMetalDevice(device)) = default_metal_device() {
        let name = device.name().to_string();
        let budget = device.recommendedMaxWorkingSetSize();
        let process_used = device.currentAllocatedSize() as u64;
        let unified = device.hasUnifiedMemory();
        let used = iokit
            .in_use_system_memory
            .or(iokit.alloc_system_memory)
            .unwrap_or(process_used);
        devices.push(DeviceResources {
            name,
            backend: "Metal".to_owned(),
            selected: true,
            unified_memory: unified,
            process_memory_used_bytes: Some(process_used),
            memory_used_bytes: Some(used),
            memory_budget_bytes: (budget > 0).then_some(budget),
            utilization_percent: iokit.device_utilization,
            renderer_utilization_percent: iokit.renderer_utilization,
            tiler_utilization_percent: iokit.tiler_utilization,
        });
    }
    devices
}

#[cfg(target_os = "macos")]
#[derive(Default)]
struct IokitGpuStats {
    device_utilization: Option<f32>,
    renderer_utilization: Option<f32>,
    tiler_utilization: Option<f32>,
    in_use_system_memory: Option<u64>,
    alloc_system_memory: Option<u64>,
}

#[cfg(target_os = "macos")]
fn read_iokit_accelerator_stats() -> IokitGpuStats {
    use std::ffi::c_char;

    use core_foundation::{
        base::{CFType, TCFType as _},
        dictionary::CFDictionary,
        number::CFNumber,
        string::CFString,
    };

    type IoObjectT = u32;
    type IoIteratorT = u32;
    type MachPortT = u32;
    type KernReturnT = i32;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut std::ffi::c_void;
        fn IOServiceGetMatchingServices(
            main_port: MachPortT,
            matching: *mut std::ffi::c_void,
            existing: *mut IoIteratorT,
        ) -> KernReturnT;
        fn IOIteratorNext(iterator: IoIteratorT) -> IoObjectT;
        fn IORegistryEntryCreateCFProperty(
            entry: IoObjectT,
            key: core_foundation::string::CFStringRef,
            allocator: core_foundation::base::CFAllocatorRef,
            options: u32,
        ) -> core_foundation::base::CFTypeRef;
        fn IOObjectRelease(object: IoObjectT) -> KernReturnT;
    }

    let mut stats = IokitGpuStats::default();
    unsafe {
        let matching = IOServiceMatching(c"IOAccelerator".as_ptr());
        if matching.is_null() {
            return stats;
        }
        let mut iterator: IoIteratorT = 0;
        if IOServiceGetMatchingServices(0, matching, &mut iterator) != 0 {
            return stats;
        }
        let prop_key = CFString::from_static_string("PerformanceStatistics");
        loop {
            let service = IOIteratorNext(iterator);
            if service == 0 {
                break;
            }
            let prop_ref = IORegistryEntryCreateCFProperty(
                service,
                prop_key.as_concrete_TypeRef(),
                std::ptr::null(),
                0,
            );
            IOObjectRelease(service);
            if prop_ref.is_null() {
                continue;
            }
            let cf_type = CFType::wrap_under_create_rule(prop_ref);
            if let Some(dict) = cf_type.downcast::<CFDictionary>() {
                let get_u64 = |key: &'static str| -> Option<u64> {
                    let k = CFString::from_static_string(key);
                    let val_ref = dict.find(k.as_concrete_TypeRef().cast())?;
                    let val = CFType::wrap_under_get_rule((*val_ref).cast());
                    let num = val.downcast::<CFNumber>()?;
                    num.to_i64().map(|n| n.max(0) as u64)
                };
                stats.device_utilization = stats
                    .device_utilization
                    .or_else(|| get_u64("Device Utilization %").map(|v| v as f32));
                stats.renderer_utilization = stats
                    .renderer_utilization
                    .or_else(|| get_u64("Renderer Utilization %").map(|v| v as f32));
                stats.tiler_utilization = stats
                    .tiler_utilization
                    .or_else(|| get_u64("Tiler Utilization %").map(|v| v as f32));
                stats.in_use_system_memory = stats
                    .in_use_system_memory
                    .or_else(|| get_u64("In use system memory"));
                stats.alloc_system_memory = stats
                    .alloc_system_memory
                    .or_else(|| get_u64("Alloc system memory"));
            }
            if stats.device_utilization.is_some() && stats.in_use_system_memory.is_some() {
                break;
            }
        }
        IOObjectRelease(iterator);
    }
    stats
}

#[cfg(target_os = "windows")]
fn collect_gpu_devices() -> Vec<DeviceResources> {
    use windows::{
        Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
            DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory6,
        },
        core::Interface as _,
    };

    let nvml = collect_nvml_devices();
    let mut devices = Vec::new();
    unsafe {
        if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory6>() {
            let mut idx = 0;
            while let Ok(adapter) = factory.EnumAdapters1(idx) {
                idx += 1;
                let Ok(desc) = adapter.GetDesc1() else {
                    continue;
                };
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                    continue;
                }
                let end = desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..end]);
                let mut mem = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                let (used, budget) = adapter
                    .cast::<IDXGIAdapter3>()
                    .ok()
                    .and_then(|a3| {
                        a3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut mem)
                            .ok()
                            .map(|()| (Some(mem.CurrentUsage), Some(mem.Budget)))
                    })
                    .unwrap_or((None, Some(desc.DedicatedVideoMemory as u64)));
                let matched_nvml = nvml
                    .iter()
                    .find(|n| n.name.eq_ignore_ascii_case(&name) || name.contains(&n.name));
                devices.push(DeviceResources {
                    name,
                    backend: if matched_nvml.is_some() {
                        "CUDA / DX12".to_owned()
                    } else {
                        "DX12".to_owned()
                    },
                    selected: devices.is_empty(),
                    unified_memory: desc.DedicatedVideoMemory == 0,
                    process_memory_used_bytes: used,
                    memory_used_bytes: matched_nvml.and_then(|n| n.memory_used_bytes).or(used),
                    memory_budget_bytes: matched_nvml
                        .and_then(|n| n.memory_budget_bytes)
                        .or(budget),
                    utilization_percent: matched_nvml.and_then(|n| n.utilization_percent),
                    ..Default::default()
                });
            }
        }
    }
    if devices.is_empty() {
        return nvml;
    }
    devices
}

#[cfg(target_os = "linux")]
fn collect_gpu_devices() -> Vec<DeviceResources> {
    let nvml = collect_nvml_devices();
    if !nvml.is_empty() {
        return nvml;
    }
    let mut devices = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return devices;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let read_u64 = |rel: &str| {
            std::fs::read_to_string(dev.join(rel))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        };
        let total = read_u64("mem_info_vram_total").or_else(|| read_u64("tile0/vram0/total_bytes"));
        let used = read_u64("mem_info_vram_used").or_else(|| read_u64("tile0/vram0/used_bytes"));
        let busy = read_u64("gpu_busy_percent").map(|v| v as f32);
        if total.is_some() || used.is_some() || busy.is_some() {
            devices.push(DeviceResources {
                name: format!("GPU ({name})"),
                backend: "Vulkan / DRM".to_owned(),
                selected: devices.is_empty(),
                unified_memory: false,
                process_memory_used_bytes: None,
                memory_used_bytes: used,
                memory_budget_bytes: total,
                utilization_percent: busy,
                ..Default::default()
            });
        }
    }
    devices
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn collect_nvml_devices() -> Vec<DeviceResources> {
    use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};

    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }
    #[repr(C)]
    #[derive(Default)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    let lib_names: &[&str] = if cfg!(target_os = "windows") {
        &["nvml.dll"]
    } else {
        &["libnvidia-ml.so.1", "libnvidia-ml.so"]
    };
    let lib = lib_names
        .iter()
        .find_map(|name| unsafe { libloading::Library::new(name).ok() });
    let Some(lib) = lib else {
        return Vec::new();
    };
    let mut devices = Vec::new();
    unsafe {
        let Ok(init) = lib.get::<unsafe extern "C" fn() -> c_int>(b"nvmlInit_v2\0") else {
            return devices;
        };
        let Ok(shutdown) = lib.get::<unsafe extern "C" fn() -> c_int>(b"nvmlShutdown\0") else {
            return devices;
        };
        let Ok(get_count) =
            lib.get::<unsafe extern "C" fn(*mut c_uint) -> c_int>(b"nvmlDeviceGetCount_v2\0")
        else {
            return devices;
        };
        let Ok(get_handle) = lib.get::<unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int>(
            b"nvmlDeviceGetHandleByIndex_v2\0",
        ) else {
            return devices;
        };
        let Ok(get_name) = lib
            .get::<unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int>(
                b"nvmlDeviceGetName\0",
            )
        else {
            return devices;
        };
        let Ok(get_mem) = lib
            .get::<unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int>(
                b"nvmlDeviceGetMemoryInfo\0",
            )
        else {
            return devices;
        };
        let get_util = lib
            .get::<unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int>(
                b"nvmlDeviceGetUtilizationRates\0",
            )
            .ok();

        if init() != 0 {
            return devices;
        }
        let mut count: c_uint = 0;
        if get_count(&mut count) == 0 {
            for index in 0..count {
                let mut handle: *mut c_void = std::ptr::null_mut();
                if get_handle(index, &mut handle) != 0 {
                    continue;
                }
                let mut buf = [0u8; 96];
                let name = if get_name(handle, buf.as_mut_ptr().cast(), buf.len() as c_uint) == 0 {
                    CStr::from_ptr(buf.as_ptr().cast())
                        .to_string_lossy()
                        .into_owned()
                } else {
                    format!("NVIDIA GPU {index}")
                };
                let mut mem = NvmlMemory::default();
                let (used, total) = if get_mem(handle, &mut mem) == 0 {
                    (Some(mem.used), Some(mem.total))
                } else {
                    (None, None)
                };
                let util = get_util.as_ref().and_then(|f| {
                    let mut u = NvmlUtilization::default();
                    (f(handle, &mut u) == 0).then_some(u.gpu as f32)
                });
                devices.push(DeviceResources {
                    name,
                    backend: "CUDA".to_owned(),
                    selected: index == 0,
                    unified_memory: false,
                    process_memory_used_bytes: None,
                    memory_used_bytes: used,
                    memory_budget_bytes: total,
                    utilization_percent: util,
                    ..Default::default()
                });
            }
        }
        let _ = shutdown();
    }
    devices
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
fn collect_gpu_devices() -> Vec<DeviceResources> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collector_samples_self_process_without_scanning_unrelated_metrics() {
        let mut collector = Collector::new();
        let snap = collector.collect(Vec::new());
        assert!(snap.cpu_cores >= 1);
        assert!(snap.system_memory_total_bytes > 0);
        assert!(snap.process_memory_bytes > 0);
        assert!(snap.visually_equal(&snap));
    }
}

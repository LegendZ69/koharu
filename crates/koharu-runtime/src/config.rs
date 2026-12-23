//! `[hardware]` settings: GPU selection, CPU thread pools, and runtime tuning.
//! Every default matches upstream `https://github.com/koharu-rs/koharu`.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// Upstream `koharu-rs/koharu` default max pages in flight (`AHEAD = 3`).
pub const DEFAULT_MAX_IN_FLIGHT_PAGES: u32 = 3;

/// Upstream `koharu-rs/koharu` default idle model keep-alive (`KEEP = 5 min`).
pub const DEFAULT_MODEL_KEEP_ALIVE_SECS: u32 = 300;

/// `[hardware]` section in `~/.koharu/config.toml`.
///
/// Every field defaults to upstream `https://github.com/koharu-rs/koharu`
/// behavior so an unmodified config runs with exact upstream defaults.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, specta::Type)]
#[serde(default)]
pub struct HardwareConfig {
    /// Preferred GPU device name (e.g. `MTL0`, `CUDA0`, `ROCm0`, `Vulkan0`).
    /// `None` selects the highest-ranked usable GPU automatically (upstream default).
    pub device: Option<String>,
    /// Rayon global CPU thread pool size (startup setting).
    /// `None` keeps Rayon's default (all logical CPUs unless `RAYON_NUM_THREADS` is set).
    pub rayon_threads: Option<u32>,
    /// Tokio async worker thread count (startup setting).
    /// `None` keeps Tokio's default (all logical CPUs).
    pub tokio_worker_threads: Option<u32>,
    /// Tokio max blocking thread pool size (startup setting).
    /// `None` keeps Tokio's default (`512`).
    pub tokio_max_blocking_threads: Option<u32>,
    /// PyTorch (`libtorch`) intra-op CPU threads (applied live).
    /// `None` keeps libtorch's default thread count.
    pub torch_threads: Option<u32>,
    /// Local LLM (`llama.cpp`) CPU threads for prompt & decode (applied on next model load).
    /// `None` uses upstream's `num_cpus::get_physical().min(8)`.
    pub llm_threads: Option<u32>,
    /// Maximum pages in flight across local-GPU pipeline stages (applied live).
    /// `None` uses upstream's `3` (`AHEAD = 3`).
    pub max_in_flight_pages: Option<u32>,
    /// Idle timeout in seconds before unused models unload (applied live).
    /// `None` uses upstream's `300` seconds (5 minutes).
    pub model_keep_alive_secs: Option<u32>,
    /// Flush libtorch's GPU caching allocator after each stage call (applied live).
    /// `false` (upstream default) flushes only on load, unload, run rest, and shutdown.
    pub flush_gpu_cache_after_stage: bool,
    /// Enable parallel multi-stage & multi-process pipeline execution stacked on
    /// top of the active preset or Koharu defaults (applied live).
    /// `false` (upstream default) keeps exact upstream single-pool admission and
    /// sequential translation; `true` runs distinct stages and hosted translation
    /// batches concurrently while preserving all preset hardware parameters.
    pub parallel_stages: bool,
    /// Override libtorch's cuDNN / MIOpen switch (`None` = upstream default: on,
    /// except off for ROCm on Windows).
    pub cudnn_enabled: Option<bool>,
    /// Enable libtorch's cuDNN autotuner benchmark (`false` = upstream default).
    pub cudnn_benchmark: bool,
}

impl HardwareConfig {
    /// Clamps numeric fields to safe runtime bounds before saving or applying.
    pub fn sanitize(&mut self) {
        let max_threads = logical_cores().max(1);
        self.device = self
            .device
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        self.rayon_threads = self.rayon_threads.map(|n| n.clamp(1, max_threads));
        self.tokio_worker_threads = self.tokio_worker_threads.map(|n| n.clamp(1, max_threads));
        self.tokio_max_blocking_threads = self.tokio_max_blocking_threads.map(|n| n.clamp(1, 512));
        self.torch_threads = self.torch_threads.map(|n| n.clamp(1, max_threads));
        self.llm_threads = self.llm_threads.map(|n| n.clamp(1, max_threads));
        self.max_in_flight_pages = self.max_in_flight_pages.map(|n| n.clamp(1, 16));
        self.model_keep_alive_secs = self.model_keep_alive_secs.map(|n| n.min(3600));
    }

    /// Resolved in-flight page limit (upstream default: `3`).
    #[must_use]
    pub fn resolved_max_in_flight_pages(&self) -> usize {
        self.max_in_flight_pages
            .map(|n| (n as usize).clamp(1, 16))
            .unwrap_or(DEFAULT_MAX_IN_FLIGHT_PAGES as usize)
    }

    /// Resolved idle keep-alive seconds (upstream default: `300`).
    #[must_use]
    pub fn resolved_model_keep_alive_secs(&self) -> u64 {
        u64::from(
            self.model_keep_alive_secs
                .map(|n| n.min(3600))
                .unwrap_or(DEFAULT_MODEL_KEEP_ALIVE_SECS),
        )
    }

    /// Resolved local LLM thread count (upstream default: `physical_cores.min(8)`).
    #[must_use]
    pub fn resolved_llm_threads(&self) -> u32 {
        self.llm_threads
            .map(|n| n.clamp(1, logical_cores().max(1)))
            .unwrap_or_else(default_llm_threads)
    }
}

impl koharu_config::Section for HardwareConfig {
    const NAME: &'static str = "hardware";
}

/// Machine hardware specs and startup runtime state so Settings -> Hardware can
/// display upstream defaults, system core counts, and restart hints accurately.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, specta::Type)]
pub struct HardwareCapabilities {
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub performance_cores: u32,
    pub default_llm_threads: u32,
    pub default_max_in_flight_pages: u32,
    pub default_model_keep_alive_secs: u32,
    pub active_device: Option<String>,
    pub startup_device: Option<String>,
    pub startup_rayon_threads: Option<u32>,
    pub startup_tokio_worker_threads: Option<u32>,
    pub startup_tokio_max_blocking_threads: Option<u32>,
}

#[derive(Clone, Debug, Default)]
struct StartupHardware {
    device: Option<String>,
    rayon_threads: Option<u32>,
    tokio_worker_threads: Option<u32>,
    tokio_max_blocking_threads: Option<u32>,
}

static STARTUP_HARDWARE: OnceLock<StartupHardware> = OnceLock::new();

/// Records the startup `[hardware]` values applied when the process launched.
pub fn record_startup_hardware(config: &HardwareConfig) {
    let _ = STARTUP_HARDWARE.set(StartupHardware {
        device: config.device.clone(),
        rayon_threads: config.rayon_threads,
        tokio_worker_threads: config.tokio_worker_threads,
        tokio_max_blocking_threads: config.tokio_max_blocking_threads,
    });
}

/// Reads `[hardware]` from `~/.koharu/config.toml`, falling back to upstream defaults.
#[must_use]
pub fn hardware_config() -> HardwareConfig {
    let mut cfg = koharu_config::get::<HardwareConfig>().unwrap_or_default();
    cfg.sanitize();
    cfg
}

/// Logical CPU count on this machine.
#[must_use]
pub fn logical_cores() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1)
        .max(1)
}

/// Physical CPU core count on this machine.
#[must_use]
pub fn physical_cores() -> u32 {
    (num_cpus::get_physical() as u32).max(1)
}

/// Upstream `koharu-rs/koharu` default local LLM thread count (`physical_cores.min(8)`).
#[must_use]
pub fn default_llm_threads() -> u32 {
    physical_cores().clamp(1, 8)
}

/// Machine hardware capabilities and process-startup configuration snapshot.
#[must_use]
pub fn capabilities() -> HardwareCapabilities {
    let startup = STARTUP_HARDWARE.get().cloned().unwrap_or_default();
    HardwareCapabilities {
        logical_cores: logical_cores(),
        physical_cores: physical_cores(),
        performance_cores: crate::performance_cores() as u32,
        default_llm_threads: default_llm_threads(),
        default_max_in_flight_pages: DEFAULT_MAX_IN_FLIGHT_PAGES,
        default_model_keep_alive_secs: DEFAULT_MODEL_KEEP_ALIVE_SECS,
        active_device: crate::active_device_name(),
        startup_device: startup.device,
        startup_rayon_threads: startup.rayon_threads,
        startup_tokio_worker_threads: startup.tokio_worker_threads,
        startup_tokio_max_blocking_threads: startup.tokio_max_blocking_threads,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_upstream_koharu() {
        let cfg = HardwareConfig::default();
        assert_eq!(cfg.device, None);
        assert_eq!(cfg.rayon_threads, None);
        assert_eq!(cfg.tokio_worker_threads, None);
        assert_eq!(cfg.tokio_max_blocking_threads, None);
        assert_eq!(cfg.torch_threads, None);
        assert_eq!(cfg.llm_threads, None);
        assert_eq!(cfg.max_in_flight_pages, None);
        assert_eq!(cfg.model_keep_alive_secs, None);
        assert!(!cfg.flush_gpu_cache_after_stage);
        assert!(!cfg.parallel_stages);
        assert_eq!(cfg.cudnn_enabled, None);
        assert!(!cfg.cudnn_benchmark);
        assert_eq!(cfg.resolved_max_in_flight_pages(), 3);
        assert_eq!(cfg.resolved_model_keep_alive_secs(), 300);
        assert_eq!(cfg.resolved_llm_threads(), default_llm_threads());
    }

    #[test]
    fn sanitize_clamps_out_of_range_values() {
        let mut cfg = HardwareConfig {
            device: Some("  ".to_owned()),
            rayon_threads: Some(0),
            tokio_worker_threads: Some(9999),
            tokio_max_blocking_threads: Some(2000),
            torch_threads: Some(0),
            llm_threads: Some(9999),
            max_in_flight_pages: Some(99),
            model_keep_alive_secs: Some(99999),
            flush_gpu_cache_after_stage: true,
            parallel_stages: true,
            cudnn_enabled: Some(false),
            cudnn_benchmark: true,
        };
        cfg.sanitize();
        assert_eq!(cfg.device, None);
        assert_eq!(cfg.rayon_threads, Some(1));
        assert_eq!(cfg.tokio_worker_threads, Some(logical_cores()));
        assert_eq!(cfg.tokio_max_blocking_threads, Some(512));
        assert_eq!(cfg.torch_threads, Some(1));
        assert_eq!(cfg.llm_threads, Some(logical_cores()));
        assert_eq!(cfg.max_in_flight_pages, Some(16));
        assert_eq!(cfg.model_keep_alive_secs, Some(3600));
    }
}

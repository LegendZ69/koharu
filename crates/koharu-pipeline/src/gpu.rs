//! The thread that owns the models and runs one call at a time, as
//! koharu-llm's engine thread owns its model, so a model is never shared and
//! needs no lock. Calls wait in a fair priority queue: upkeep goes first,
//! interactive runs preempt batch runs at the next call, and batch runs from
//! different open projects share GPU time fairly so no window starves behind
//! another. A model loads the first time a stage asks for it and stays
//! until the settings switch away from it, `unload` is called, or the
//! pipeline ends; one no setting uses, which a run brought, stays five minutes
//! after a run last ended. Nothing is unloaded to make room: a model that doesn't fit
//! fails, naming the memory free when it began to load. The stages know their
//! models; this knows only their keys.

use std::{
    any::Any,
    collections::{HashMap, HashSet},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

use bytesize::ByteSize;
use koharu_runtime::{Backend, Device, HardwareConfig};
use koharu_scene::ProjectId;
use koharu_torch::Cuda;
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;

use crate::{
    Error, Result, RunId, Stage,
    scheduler::{Mode, Priority},
};

/// Summary of a model currently resident on the pipeline GPU thread.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, specta::Type)]
pub struct LoadedModel {
    pub stage: Stage,
    pub name: String,
    pub device: String,
}

/// Work for the GPU thread.
pub(crate) type Work = Box<dyn FnOnce(&mut Models) + Send>;

/// A call's place in line: model upkeep goes ahead of every stage's call,
/// interactive stages preempt batch stages, and batch stages from different
/// projects share GPU time fairly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Turn {
    Upkeep,
    Stage {
        project: ProjectId,
        priority: Priority,
    },
}

/// The way to the GPU thread. It ends, unloading the models and joining its
/// thread, once `shutdown` is called or every handle drops.
#[derive(Clone)]
pub(crate) struct Gpu(Arc<GpuInner>);

struct GpuInner {
    sender: Mutex<Option<mpsc::Sender<(Turn, Work)>>>,
    shutdown: CancellationToken,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl GpuInner {
    fn stop_and_join(&self) {
        self.shutdown.cancel();
        self.sender.lock().take();
        if let Some(handle) = self.thread.lock().take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for GpuInner {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

impl Gpu {
    pub(crate) fn spawn(
        runtime: Handle,
        mirror: Arc<RwLock<Vec<LoadedModel>>>,
        hardware: Arc<RwLock<HardwareConfig>>,
    ) -> Self {
        let (sender, receiver) = mpsc::channel::<(Turn, Work)>();
        let shutdown = CancellationToken::new();
        let loading = Arc::new(Mutex::new(()));
        let guard = Shutdown {
            token: shutdown.clone(),
            loading: Arc::clone(&loading),
        };
        runtime.spawn(async move {
            let _guard = guard;
            std::future::pending::<()>().await;
        });
        let worker_shutdown = shutdown.clone();
        let thread = std::thread::Builder::new()
            .name("koharu-pipeline-gpu".to_owned())
            .spawn(move || {
                let mut models = Models {
                    runtime,
                    shutdown: worker_shutdown,
                    loading,
                    loaded: HashMap::new(),
                    device: None,
                    mirror,
                    hardware,
                };
                let mut queue = FairQueue::default();
                const IDLE_RESET: Duration = Duration::from_secs(5);
                const MPS_TRIM_CHECK_INTERVAL: u32 = 8;
                let mut calls_since_trim: u32 = 0;
                koharu_runtime::set_utility_qos();
                loop {
                    if models.shutdown.is_cancelled() {
                        break;
                    }
                    // Drain any calls already waiting in the channel before
                    // waiting so fairness state survives back-to-back calls
                    // across windows. Like upstream koharu-rs/koharu, libtorch's
                    // caching allocator is NOT flushed mid-run on momentary
                    // queue gaps (flushing MPS/CUDA mid-run stalls the stream
                    // and forces kernel heap reallocation on the very next call);
                    // it is flushed only on load, unload, when all runs end
                    // (`Scheduler::rest`), and on shutdown.
                    for (turn, work) in receiver.try_iter() {
                        queue.push(turn, work);
                    }
                    if queue.is_empty() {
                        let idle_since = Instant::now();
                        match receiver.recv() {
                            Ok((turn, work)) => {
                                if idle_since.elapsed() >= IDLE_RESET {
                                    queue.reset_idle();
                                }
                                queue.push(turn, work);
                                for (turn, work) in receiver.try_iter() {
                                    queue.push(turn, work);
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    if models.shutdown.is_cancelled() {
                        break;
                    }
                    if let Some(call) = queue.pop() {
                        let is_stage = matches!(call.turn, Turn::Stage { .. });
                        let batch_project = match call.turn {
                            Turn::Stage { project, priority } if priority.mode == Mode::Batch => {
                                Some(project)
                            }
                            _ => None,
                        };
                        if batch_project.is_some() {
                            koharu_runtime::set_utility_qos();
                        } else {
                            koharu_runtime::set_user_initiated_qos();
                        }
                        let started = Instant::now();
                        koharu_runtime::with_autorelease_pool(|| (call.work)(&mut models));
                        if let Some(project) = batch_project {
                            queue.record_batch(project, started.elapsed().as_micros() as u64);
                        }
                        if is_stage {
                            calls_since_trim = calls_since_trim.saturating_add(1);
                            let force_flush = models.hardware.read().flush_gpu_cache_after_stage;
                            let metal_trim = matches!(
                                models.device.map(|dev| dev.backend),
                                Some(Backend::Metal)
                            ) && (koharu_runtime::memory_pressure_elevated()
                                || (calls_since_trim >= MPS_TRIM_CHECK_INTERVAL
                                    && koharu_runtime::metal_memory_usage().is_some_and(
                                        |(used, budget)| budget > 0 && used > budget / 5,
                                    )));
                            if force_flush || metal_trim {
                                koharu_runtime::with_autorelease_pool(|| models.empty_cache());
                                calls_since_trim = 0;
                            }
                        }
                    }
                }
                // Drop every loaded model and flush libtorch's caching allocator
                // before the thread exits so MPS/CUDA tensors are never freed
                // concurrently with C++ static destructors at process exit.
                koharu_runtime::with_autorelease_pool(|| {
                    if !models.loaded.is_empty() {
                        models.loaded.clear();
                        models.empty_cache();
                        models.sync_mirror();
                    } else {
                        models.empty_cache();
                    }
                });
            })
            .expect("the OS starts a thread");
        Self(Arc::new(GpuInner {
            sender: Mutex::new(Some(sender)),
            shutdown,
            thread: Mutex::new(Some(thread)),
        }))
    }

    /// Queues `work` at `turn`.
    pub(crate) fn run(&self, turn: Turn, work: impl FnOnce(&mut Models) + Send + 'static) {
        if let Some(sender) = self.0.sender.lock().as_ref() {
            let _ = sender.send((turn, Box::new(work)));
        }
    }

    /// Stops any in-flight model load, drops all resident models, and waits for
    /// the GPU thread to exit cleanly.
    pub(crate) fn shutdown(&self) {
        self.0.stop_and_join();
    }

    /// Gives back to the device what libtorch's caching allocator keeps of
    /// the tensors calls freed, ahead of the calls queued. The cache grows
    /// page by page, as pages need different sizes, and the device counts
    /// it as used.
    pub(crate) fn empty_cache(&self) {
        self.run(Turn::Upkeep, |models| models.empty_cache());
    }

    /// Re-applies live `[hardware]` settings (libtorch CPU threads and cuDNN
    /// switches) on the GPU thread if libtorch has already loaded.
    pub(crate) fn apply_hardware(&self) {
        self.run(Turn::Upkeep, |models| {
            if let Some(device) = models.device {
                let hw = models.hardware.read().clone();
                apply_torch_hardware(device, &hw);
            }
        });
    }
}

/// Dropped when the runtime shuts down, which drops its tasks before it stops
/// its timers: it stops a load, then waits for it to leave the runtime, as a
/// load already polling doesn't see the stop until its next poll, and reaches
/// a stopped timer in this one when its connections close under it.
struct Shutdown {
    token: CancellationToken,
    loading: Arc<Mutex<()>>,
}

impl Drop for Shutdown {
    fn drop(&mut self) {
        self.token.cancel();
        drop(self.loading.lock());
    }
}

/// Maximum GPU-time credit (30s) a returning project keeps relative to the
/// active floor after a long pause (such as waiting on a hosted rate limit),
/// large enough to cover slow generative inpainting turns while preventing a
/// long-idle window from monopolizing the GPU when it resumes.
const MAX_LAG_US: u64 = 30_000_000;

/// A queued call for the GPU thread.
struct Call<W = Work> {
    turn: Turn,
    sent: u64,
    work: W,
}

/// Fair GPU queue with CFS-style virtual runtime across concurrent batch
/// projects, preserving strict `Upkeep > Interactive > Batch` priority and
/// `(run, page, stage, sent)` ordering within each project.
struct FairQueue<W = Work> {
    calls: Vec<Call<W>>,
    vruntime_us: HashMap<ProjectId, u64>,
    last_served: HashMap<ProjectId, u64>,
    last_run: HashMap<ProjectId, RunId>,
    last_batch_project: Option<ProjectId>,
    served_seq: u64,
    sent: u64,
}

impl<W> Default for FairQueue<W> {
    fn default() -> Self {
        Self {
            calls: Vec::new(),
            vruntime_us: HashMap::new(),
            last_served: HashMap::new(),
            last_run: HashMap::new(),
            last_batch_project: None,
            served_seq: 0,
            sent: 0,
        }
    }
}

impl<W> FairQueue<W> {
    fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    fn reset_idle(&mut self) {
        self.vruntime_us.clear();
        self.last_served.clear();
        self.last_run.clear();
        self.last_batch_project = None;
        self.served_seq = 0;
    }

    /// Baseline virtual runtime across currently queued batch projects and the
    /// most recently served batch project so newly started windows join at the
    /// live floor without inheriting stale backlog credit.
    fn floor(&self) -> u64 {
        let queued_min = self.calls.iter().filter_map(|call| match call.turn {
            Turn::Stage { project, priority } if priority.mode == Mode::Batch => {
                self.vruntime_us.get(&project).copied()
            }
            _ => None,
        });
        let recent = self
            .last_batch_project
            .and_then(|project| self.vruntime_us.get(&project).copied());
        queued_min.chain(recent).min().unwrap_or(0)
    }

    fn push(&mut self, turn: Turn, work: W) {
        if let Turn::Stage { project, priority } = turn
            && priority.mode == Mode::Batch
        {
            let floor = self.floor();
            let same_run = self.last_run.get(&project) == Some(&priority.run);
            if !same_run {
                self.vruntime_us.insert(project, floor);
                self.last_served.insert(project, 0);
                self.last_run.insert(project, priority.run);
            } else {
                let min_allowed = floor.saturating_sub(MAX_LAG_US);
                let entry = self.vruntime_us.entry(project).or_insert(floor);
                if *entry < min_allowed {
                    *entry = min_allowed;
                }
            }
        }
        let sent = self.sent;
        self.sent += 1;
        self.calls.push(Call { turn, sent, work });
    }

    fn pop(&mut self) -> Option<Call<W>> {
        let (index, _) = self
            .calls
            .iter()
            .enumerate()
            .min_by_key(|(_, call)| match call.turn {
                Turn::Upkeep => (0u8, 0u64, 0u64, RunId(0), 0usize, Stage::Detect, call.sent),
                Turn::Stage { priority, .. } if priority.mode == Mode::Interactive => (
                    1u8,
                    0u64,
                    0u64,
                    priority.run,
                    priority.page,
                    priority.stage,
                    call.sent,
                ),
                Turn::Stage { project, priority } => (
                    2u8,
                    self.vruntime_us.get(&project).copied().unwrap_or(0),
                    self.last_served.get(&project).copied().unwrap_or(0),
                    priority.run,
                    priority.page,
                    priority.stage,
                    call.sent,
                ),
            })?;
        Some(self.calls.swap_remove(index))
    }

    fn record_batch(&mut self, project: ProjectId, elapsed_us: u64) {
        self.served_seq += 1;
        self.last_served.insert(project, self.served_seq);
        *self.vruntime_us.entry(project).or_insert(0) += elapsed_us.max(1);
        self.last_batch_project = Some(project);
    }
}

/// A model as the settings name it: its stage, and its name there.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Key {
    pub(crate) stage: Stage,
    pub(crate) name: String,
}

/// The loaded models, which the GPU thread owns.
pub(crate) struct Models {
    runtime: Handle,
    shutdown: CancellationToken,
    /// Held while a load is on the runtime.
    loading: Arc<Mutex<()>>,
    loaded: HashMap<Key, Box<dyn Any + Send>>,
    /// The runtime's device, once a model has loaded on it.
    device: Option<&'static Device>,
    /// Snapshot mirrored for system resource telemetry without blocking the GPU thread.
    mirror: Arc<RwLock<Vec<LoadedModel>>>,
    /// Live `[hardware]` settings shared with the scheduler and desktop commands.
    hardware: Arc<RwLock<HardwareConfig>>,
}

impl Models {
    fn sync_mirror(&self) {
        let device = self
            .device
            .map(|dev| dev.description.clone())
            .unwrap_or_else(|| "CPU".to_owned());
        let mut list: Vec<LoadedModel> = self
            .loaded
            .keys()
            .map(|key| LoadedModel {
                stage: key.stage,
                name: key.name.clone(),
                device: device.clone(),
            })
            .collect();
        list.sort_by(|a, b| (a.stage, &a.name).cmp(&(b.stage, &b.name)));
        *self.mirror.write() = list;
    }

    /// The model `key` names, which `load` gives the first time, on the
    /// runtime's device. If loading fails while other stages' models are
    /// resident (e.g. VRAM pressure), evicts those models, empties libtorch's
    /// cache, and retries once.
    pub(crate) fn get<M, F>(
        &mut self,
        key: &Key,
        mut load: impl FnMut(&'static Device) -> F,
    ) -> Result<&M>
    where
        M: Send + 'static,
        F: Future<Output = anyhow::Result<M>>,
    {
        if !self.loaded.contains_key(key) {
            let _span = tracing::info_span!("load", model = %key.name).entered();
            let attempt = |models: &Models, load: &mut dyn FnMut(&'static Device) -> F| {
                let shutdown = &models.shutdown;
                let hardware = models.hardware.read().clone();
                let _loading = models.loading.lock();
                models.runtime.block_on(async {
                    tokio::select! {
                        biased;
                        () = shutdown.cancelled() => Err(Error::Shutdown),
                        loaded = loaded(key, &hardware, |device| load(device)) => loaded,
                    }
                })
            };
            let (model, device) = match attempt(self, &mut load) {
                Ok(ok) => ok,
                Err(Error::Shutdown) => return Err(Error::Shutdown),
                Err(first_err) if !self.loaded.is_empty() => {
                    tracing::warn!(
                        model = %key.name,
                        "model load failed while {} other model(s) resident; evicting and retrying: {first_err}",
                        self.loaded.len()
                    );
                    self.loaded.clear();
                    self.empty_cache();
                    self.sync_mirror();
                    attempt(self, &mut load)?
                }
                Err(err) => return Err(err),
            };
            self.device = Some(device);
            self.loaded.insert(key.clone(), Box::new(model));
            self.sync_mirror();
        }
        if let Some(device) = self.device
            && Cuda::device_count() > 0
        {
            Cuda::set_device(device.index as i64).map_err(|source| Error::Stage {
                stage: key.stage,
                source: source.into(),
            })?;
        }
        Ok(self.loaded[key]
            .downcast_ref()
            .expect("a key loads one kind of model"))
    }

    /// Unloads every model `wanted` doesn't hold, and gives what they held
    /// back to the device: libtorch's cache keeps it otherwise, and the
    /// device counts it as used (koharu-rs/koharu#1484).
    pub(crate) fn retain(&mut self, wanted: &HashSet<Key>) {
        let loaded = self.loaded.len();
        self.loaded.retain(|key, _| wanted.contains(key));
        if self.loaded.len() < loaded {
            self.empty_cache();
            self.sync_mirror();
        }
    }

    /// Empties libtorch's cache. It's left until a model has loaded on the
    /// device: before, the runtime hasn't loaded libtorch, as a project
    /// opening stops what isn't running.
    fn empty_cache(&self) {
        if self.device.is_some()
            && let Err(error) = koharu_torch::empty_cache()
        {
            tracing::warn!("libtorch's cache wasn't emptied: {error}");
        }
    }
}

/// The model `load` gives on the runtime's device, with the device, libtorch's
/// cache emptied first: its caching allocator keeps what its tensors freed,
/// and the device counts that as used, so llama.cpp and stable-diffusion.cpp,
/// which fit themselves to free memory, wouldn't see it as free.
async fn loaded<M, F>(
    key: &Key,
    hardware: &HardwareConfig,
    load: impl FnOnce(&'static Device) -> F,
) -> Result<(M, &'static Device)>
where
    F: Future<Output = anyhow::Result<M>>,
{
    let device = koharu_runtime::device()
        .await
        .map_err(|source| Error::Load {
            model: key.name.clone(),
            device: "no device".to_owned(),
            free: ByteSize(0),
            reserved: ByteSize(0),
            active: ByteSize(0),
            source,
        })?;
    let cuda = Cuda::device_count() > 0;
    apply_torch_hardware(device, hardware);
    koharu_torch::empty_cache().map_err(|source| failure(key, device, cuda, source.into()))?;
    let model = load(device)
        .await
        .map_err(|source| failure(key, device, cuda, source))?;
    Ok((model, device))
}

/// Applies live `[hardware]` settings to libtorch once loaded. Captures
/// libtorch's unmodified upstream default intra-op thread count on first call
/// so resetting `torch_threads` back to `None` restores the upstream default.
fn apply_torch_hardware(device: &Device, hardware: &HardwareConfig) {
    static DEFAULT_TORCH_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let default_threads = *DEFAULT_TORCH_THREADS.get_or_init(koharu_torch::num_threads);
    if std::env::var_os("OMP_NUM_THREADS").is_none() {
        let target = hardware
            .torch_threads
            .map(|n| n.max(1) as usize)
            .unwrap_or(default_threads);
        koharu_torch::set_num_threads(target);
    }
    if Cuda::is_available() {
        let default_cudnn = !(cfg!(windows) && matches!(device.backend, Backend::Rocm { .. }));
        Cuda::set_user_enabled_cudnn(hardware.cudnn_enabled.unwrap_or(default_cudnn));
        Cuda::cudnn_set_benchmark(hardware.cudnn_benchmark);
    }
}

/// The load failure, with the memory free on `device` and libtorch's.
fn failure(key: &Key, device: &Device, cuda: bool, source: anyhow::Error) -> Error {
    let held = cuda
        .then(|| Cuda::memory(device.index as i64).ok())
        .flatten();
    Error::Load {
        model: key.name.clone(),
        device: device.description.clone(),
        free: ByteSize(device.memory().free),
        reserved: ByteSize(held.map_or(0, |held| held.reserved)),
        active: ByteSize(held.map_or(0, |held| held.active)),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_id(n: u128) -> ProjectId {
        ProjectId(koharu_scene::Uuid::from_u128(n))
    }

    fn batch_turn(project: ProjectId, run: u64, page: usize, stage: Stage) -> Turn {
        Turn::Stage {
            project,
            priority: Priority {
                mode: Mode::Batch,
                run: RunId(run),
                page,
                stage,
            },
        }
    }

    fn interactive_turn(project: ProjectId, run: u64, page: usize, stage: Stage) -> Turn {
        Turn::Stage {
            project,
            priority: Priority {
                mode: Mode::Interactive,
                run: RunId(run),
                page,
                stage,
            },
        }
    }

    #[test]
    fn fair_queue_interleaves_projects_by_gpu_time_and_preserves_preemption() {
        let project_a = project_id(1);
        let project_b = project_id(2);
        let mut queue = FairQueue::<&str>::default();

        // Project A runs heavily first (simulating a long-running window at 60s of GPU time).
        queue.push(batch_turn(project_a, 0, 0, Stage::Recognize), "a-0");
        assert_eq!(queue.pop().unwrap().work, "a-0");
        queue.record_batch(project_a, 60_000_000);

        // Project A queues another heavy batch; Project B opens later with RunId(1).
        queue.push(batch_turn(project_a, 0, 1, Stage::Recognize), "a-1");
        queue.push(batch_turn(project_b, 1, 0, Stage::Detect), "b-0");

        // Project B must run immediately ahead of A's next queued batch, not starve behind RunId(0).
        assert_eq!(queue.pop().unwrap().work, "b-0");
        queue.record_batch(project_b, 400_000);

        // Next, A (at 60.0s) runs a 3s OCR batch ahead of B (at 60.4s).
        queue.push(batch_turn(project_b, 1, 1, Stage::Detect), "b-1");
        assert_eq!(queue.pop().unwrap().work, "a-1");
        queue.record_batch(project_a, 3_000_000);

        // Now A is at 63.0s and B is at 60.4s: B's fast 400ms calls catch up before A runs again.
        queue.push(batch_turn(project_a, 0, 2, Stage::Recognize), "a-2");
        assert_eq!(queue.pop().unwrap().work, "b-1");
        queue.record_batch(project_b, 400_000);

        queue.push(batch_turn(project_b, 1, 2, Stage::Detect), "b-2");
        assert_eq!(queue.pop().unwrap().work, "b-2");
        queue.record_batch(project_b, 2_500_000); // B reaches 63.3s > A's 63.0s

        // Interactive and Upkeep still preempt all batch work.
        queue.push(batch_turn(project_b, 1, 3, Stage::Detect), "b-3");
        queue.push(
            interactive_turn(project_b, 2, 0, Stage::Inpaint),
            "interactive",
        );
        queue.push(Turn::Upkeep, "upkeep");
        assert_eq!(queue.pop().unwrap().work, "upkeep");
        assert_eq!(queue.pop().unwrap().work, "interactive");
        assert_eq!(queue.pop().unwrap().work, "a-2");
        assert_eq!(queue.pop().unwrap().work, "b-3");
    }

    #[test]
    fn fair_queue_preserves_page_and_stage_order_within_single_project() {
        let project_a = project_id(1);
        let mut queue = FairQueue::<&str>::default();

        queue.push(batch_turn(project_a, 0, 2, Stage::Detect), "p2-detect");
        queue.push(batch_turn(project_a, 0, 0, Stage::Inpaint), "p0-inpaint");
        queue.push(batch_turn(project_a, 0, 0, Stage::Recognize), "p0-ocr");
        queue.push(batch_turn(project_a, 0, 1, Stage::Detect), "p1-detect");

        assert_eq!(queue.pop().unwrap().work, "p0-ocr");
        assert_eq!(queue.pop().unwrap().work, "p0-inpaint");
        assert_eq!(queue.pop().unwrap().work, "p1-detect");
        assert_eq!(queue.pop().unwrap().work, "p2-detect");
    }

    #[tokio::test]
    async fn live_gpu_thread_serves_new_project_immediately_after_in_flight_call() {
        let gpu = Gpu::spawn(
            Handle::current(),
            Arc::new(RwLock::new(Vec::new())),
            Arc::new(RwLock::new(HardwareConfig::default())),
        );
        let project_a = project_id(10);
        let project_b = project_id(20);
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let (a0_started_tx, a0_started_rx) = std::sync::mpsc::channel();
        let (release_a0_tx, release_a0_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();

        // Start a first call on Project A that occupies the GPU thread while
        // both A's next call and B's first call arrive in the channel.
        let order_a0 = Arc::clone(&order);
        gpu.run(batch_turn(project_a, 0, 0, Stage::Detect), move |_| {
            order_a0.lock().push("a-0");
            let _ = a0_started_tx.send(());
            let _ = release_a0_rx.recv();
            std::thread::sleep(Duration::from_millis(20));
        });
        a0_started_rx.recv().expect("a-0 started");

        // Project A queues page 1 BEFORE Project B queues page 0.
        let order_a1 = Arc::clone(&order);
        gpu.run(batch_turn(project_a, 0, 1, Stage::Detect), move |_| {
            order_a1.lock().push("a-1");
            let _ = done_tx.send(());
        });
        let order_b0 = Arc::clone(&order);
        gpu.run(batch_turn(project_b, 1, 0, Stage::Detect), move |_| {
            order_b0.lock().push("b-0");
        });

        release_a0_tx.send(()).expect("release a-0");
        done_rx.await.expect("a-1 finished");
        gpu.shutdown();

        // Project B must execute immediately after A's in-flight call finishes,
        // ahead of A's queued follow-up call.
        assert_eq!(*order.lock(), vec!["a-0", "b-0", "a-1"]);
    }
}

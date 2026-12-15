//! The thread that owns the models and runs one call at a time, as
//! koharu-llm's engine thread owns its model, so a model is never shared and
//! needs no lock. Calls wait in a priority queue, so an interactive run goes
//! ahead at the next call. A model loads the first time a stage asks for it and stays
//! until the settings switch away from it, `unload` is called, or the
//! pipeline ends; one no setting uses, which a run brought, stays five minutes
//! after a run last ended. Nothing is unloaded to make room: a model that doesn't fit
//! fails, naming the memory free when it began to load. The stages know their
//! models; this knows only their keys.

use std::{
    any::Any,
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet},
    sync::{Arc, mpsc},
};

use bytesize::ByteSize;
use koharu_runtime::Device;
use koharu_torch::Cuda;
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;

use crate::{Error, Result, Stage, scheduler::Priority};

/// Summary of a model currently resident on the pipeline GPU thread.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, specta::Type)]
pub struct LoadedModel {
    pub stage: Stage,
    pub name: String,
    pub device: String,
}

/// Work for the GPU thread.
pub(crate) type Work = Box<dyn FnOnce(&mut Models) + Send>;

/// A call's place in line, the smallest first: model upkeep goes ahead of
/// every stage's call.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Turn {
    Upkeep,
    Stage(Priority),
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
    pub(crate) fn spawn(runtime: Handle, mirror: Arc<RwLock<Vec<LoadedModel>>>) -> Self {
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
                };
                let mut queue = BinaryHeap::new();
                let mut sent = 0;
                const CACHE_FLUSH_INTERVAL: u32 = 16;
                let mut calls_since_flush: u32 = 0;
                loop {
                    if models.shutdown.is_cancelled() {
                        break;
                    }
                    // Waits only when nothing is queued; release libtorch's
                    // allocator cache during idle gaps so unified memory stays
                    // lean between translation batches.
                    let first = match queue.is_empty() {
                        true => {
                            if calls_since_flush > 0 {
                                models.empty_cache();
                                calls_since_flush = 0;
                            }
                            match receiver.recv() {
                                Ok(call) => Some(call),
                                Err(_) => break,
                            }
                        }
                        false => None,
                    };
                    for (turn, work) in first.into_iter().chain(receiver.try_iter()) {
                        queue.push(Call { turn, sent, work });
                        sent += 1;
                    }
                    if models.shutdown.is_cancelled() {
                        break;
                    }
                    if let Some(call) = queue.pop() {
                        let is_stage = matches!(call.turn, Turn::Stage(_));
                        (call.work)(&mut models);
                        if is_stage {
                            calls_since_flush += 1;
                            if calls_since_flush >= CACHE_FLUSH_INTERVAL {
                                models.empty_cache();
                                calls_since_flush = 0;
                            }
                        }
                    }
                }
                // Drop every loaded model and flush libtorch's caching allocator
                // before the thread exits so MPS/CUDA tensors are never freed
                // concurrently with C++ static destructors at process exit.
                if !models.loaded.is_empty() {
                    models.loaded.clear();
                    models.empty_cache();
                    models.sync_mirror();
                } else if calls_since_flush > 0 {
                    models.empty_cache();
                }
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

/// A queued call; `BinaryHeap` pops the greatest, so the order is reversed:
/// the earliest turn, then the earliest sent.
struct Call {
    turn: Turn,
    sent: u64,
    work: Work,
}

impl Ord for Call {
    fn cmp(&self, other: &Self) -> Ordering {
        (other.turn, other.sent).cmp(&(self.turn, self.sent))
    }
}

impl PartialOrd for Call {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Call {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Call {}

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
                let _loading = models.loading.lock();
                models.runtime.block_on(async {
                    tokio::select! {
                        biased;
                        () = shutdown.cancelled() => Err(Error::Shutdown),
                        loaded = loaded(key, |device| load(device)) => loaded,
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
    koharu_torch::empty_cache().map_err(|source| failure(key, device, cuda, source.into()))?;
    let model = load(device)
        .await
        .map_err(|source| failure(key, device, cuda, source))?;
    Ok((model, device))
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

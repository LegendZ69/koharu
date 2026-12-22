//! What a run tells the app as it goes, what each run told so far, and the
//! spans each run leaves: one from its queuing to its end, made where it was
//! asked for so it continues that trace, and one for each page stage while
//! it runs.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use koharu_scene::{PageId, ProjectId};
use parking_lot::Mutex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, watch};
use tracing::{Span, info_span};

use crate::Stage;

/// How many events a slow listener can fall behind by.
const EVENTS: usize = 2048;

/// Unix wall-clock timestamp in milliseconds.
pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as u64)
}

/// A run, numbered in the order runs were asked for.
#[derive(
    Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
#[derive(specta::Type)]
pub struct RunId(pub u64);

/// Point-in-time resource reading captured alongside a stage, batch, or run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, specta::Type)]
pub struct ResourceSample {
    pub cpu_percent: Option<f32>,
    pub ram_bytes: Option<u64>,
    pub vram_bytes: Option<u64>,
}

/// LLM token usage reported by a translation request or aggregated across a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, specta::Type)]
pub struct TokenUsage {
    pub input: u64,
    pub output: u64,
    pub cached: u64,
}

impl TokenUsage {
    pub(crate) fn add(&mut self, other: Self) {
        self.input = self.input.saturating_add(other.input);
        self.output = self.output.saturating_add(other.output);
        self.cached = self.cached.saturating_add(other.cached);
    }

    pub(crate) fn is_empty(self) -> bool {
        self.input == 0 && self.output == 0 && self.cached == 0
    }
}

/// A run was queued, a batch or page stage started, finished, or failed, or a
/// run ended. A stage starts when the GPU takes it, or for a hosted
/// translation when it's sent.
#[derive(Clone, Debug, PartialEq, Serialize, specta::Type)]
// Named apart from the agent's own `Event`, which crosses to the interface
// too; JSON carries no container name.
#[serde(rename = "PipelineEvent", tag = "kind", rename_all = "snake_case")]
pub enum Event {
    /// The run's first event: the pages and stages it will execute.
    Queued {
        run: RunId,
        pages: Vec<PageId>,
        stages: Vec<Stage>,
        stage_steps: BTreeMap<Stage, usize>,
        /// Exact stages scheduled per page in this run.
        page_stages: BTreeMap<PageId, Vec<Stage>>,
        steps: usize,
        started_at_ms: u64,
    },
    /// A multi-page or single-page batch (OCR or translation) started.
    BatchStarted {
        run: RunId,
        batch_id: u64,
        stage: Stage,
        pages: Vec<PageId>,
        model: String,
        started_at_ms: u64,
    },
    /// A batch finished (or split after refusal/overflow).
    BatchFinished {
        run: RunId,
        batch_id: u64,
        stage: Stage,
        pages: Vec<PageId>,
        elapsed_ms: u64,
        queue_wait_ms: u64,
        tokens: Option<TokenUsage>,
        resources: ResourceSample,
        split: bool,
    },
    Started {
        run: RunId,
        page: PageId,
        stage: Stage,
        batch_id: Option<u64>,
        started_at_ms: u64,
    },
    Finished {
        run: RunId,
        page: PageId,
        stage: Stage,
        batch_id: Option<u64>,
        elapsed_ms: u64,
        queue_wait_ms: u64,
        inference_ms: u64,
        tokens: Option<TokenUsage>,
        resources: ResourceSample,
        /// Whether the page had no work to perform for this stage (e.g. no text blocks).
        skipped: bool,
    },
    /// A failure that is the page's alone: the run goes on.
    Failed {
        run: RunId,
        page: PageId,
        stage: Stage,
        batch_id: Option<u64>,
        elapsed_ms: u64,
        reason: String,
    },
    /// A stage stopped after a non-recoverable error while independent stages
    /// in the same run continue; `dropped_steps` counts remaining steps of
    /// that stage removed from the run.
    StageFailed {
        run: RunId,
        page: PageId,
        stage: Stage,
        reason: String,
        dropped_steps: usize,
    },
    /// A stage request hit a transient limit (such as HTTP 429 rate limiting)
    /// and is backing off before retrying automatically.
    StageRetrying {
        run: RunId,
        stage: Stage,
        batch_id: Option<u64>,
        pages: Vec<PageId>,
        attempt: u32,
        status: Option<u16>,
        retry_at_ms: u64,
        wait_ms: u64,
        reason: String,
    },
    /// A halted stage inside a live run was resumed in-place from its failed
    /// and remaining pages without restarting independent stages.
    StageRetried {
        run: RunId,
        stage: Stage,
        pages: Vec<PageId>,
        retried_failed: usize,
        restored_steps: usize,
    },
    Ended {
        run: RunId,
        outcome: Outcome,
        elapsed_ms: u64,
        peak_ram_bytes: Option<u64>,
        peak_vram_bytes: Option<u64>,
        avg_cpu_percent: Option<f32>,
        tokens: TokenUsage,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, specta::Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Outcome {
    Done,
    /// A failure that isn't one page's alone ends the run; what it finished
    /// stays.
    Failed {
        page: PageId,
        stage: Stage,
        reason: String,
    },
    Stopped,
}

/// Callback returning the latest process/GPU resource snapshot.
pub type ResourceSampler = Arc<dyn Fn() -> ResourceSample + Send + Sync>;

/// Where events go: every run's history, aggregate telemetry, and spans, then
/// whoever listens. Recording as they're sent means a history never misses
/// one, however slow a listener.
#[derive(Clone)]
pub(crate) struct Events {
    sender: broadcast::Sender<Event>,
    runs: Arc<Mutex<HashMap<RunId, Record>>>,
    sampler: ResourceSampler,
}

struct Record {
    project: Option<ProjectId>,
    events: Vec<Event>,
    /// Whether the run ended, which a waiting history watches.
    ended: watch::Sender<bool>,
    /// The run's span until it ends.
    span: Option<Span>,
    /// Each page stage's span while it runs.
    stages: BTreeMap<(PageId, Stage), Span>,
    started: Instant,
    peak_ram_bytes: Option<u64>,
    peak_vram_bytes: Option<u64>,
    cpu_sum: f64,
    cpu_samples: u64,
    tokens: TokenUsage,
}

impl Record {
    fn new() -> Self {
        Self {
            project: None,
            events: Vec::new(),
            ended: watch::channel(false).0,
            span: None,
            stages: BTreeMap::new(),
            started: Instant::now(),
            peak_ram_bytes: None,
            peak_vram_bytes: None,
            cpu_sum: 0.0,
            cpu_samples: 0,
            tokens: TokenUsage::default(),
        }
    }

    fn observe_resources(&mut self, sample: ResourceSample) {
        if let Some(ram) = sample.ram_bytes {
            self.peak_ram_bytes = Some(self.peak_ram_bytes.map_or(ram, |cur| cur.max(ram)));
        }
        if let Some(vram) = sample.vram_bytes {
            self.peak_vram_bytes = Some(self.peak_vram_bytes.map_or(vram, |cur| cur.max(vram)));
        }
        if let Some(cpu) = sample.cpu_percent
            && cpu.is_finite()
        {
            self.cpu_sum += f64::from(cpu);
            self.cpu_samples += 1;
        }
    }
}

impl Events {
    pub(crate) fn new(sampler: ResourceSampler) -> Self {
        Self {
            sender: broadcast::channel(EVENTS).0,
            runs: Arc::default(),
            sampler,
        }
    }

    pub(crate) fn sample_resources(&self) -> ResourceSample {
        (self.sampler)()
    }

    pub(crate) fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.sender.subscribe()
    }

    /// Emits `Event::Ended` populated with the run's aggregated elapsed time,
    /// peak RAM/VRAM, average CPU, and total token usage.
    pub(crate) fn end_run(&self, run: RunId, outcome: Outcome) {
        let sample = self.sample_resources();
        let (elapsed_ms, peak_ram_bytes, peak_vram_bytes, avg_cpu_percent, tokens) = {
            let mut runs = self.runs.lock();
            let record = runs.entry(run).or_insert_with(Record::new);
            record.observe_resources(sample);
            let avg_cpu = (record.cpu_samples > 0)
                .then(|| (record.cpu_sum / record.cpu_samples as f64) as f32);
            (
                record.started.elapsed().as_millis() as u64,
                record.peak_ram_bytes,
                record.peak_vram_bytes,
                avg_cpu,
                record.tokens,
            )
        };
        self.send(Event::Ended {
            run,
            outcome,
            elapsed_ms,
            peak_ram_bytes,
            peak_vram_bytes,
            avg_cpu_percent,
            tokens,
        });
    }

    pub(crate) fn send(&self, event: Event) {
        let (Event::Queued { run, .. }
        | Event::BatchStarted { run, .. }
        | Event::BatchFinished { run, .. }
        | Event::Started { run, .. }
        | Event::Finished { run, .. }
        | Event::Failed { run, .. }
        | Event::StageFailed { run, .. }
        | Event::StageRetrying { run, .. }
        | Event::StageRetried { run, .. }
        | Event::Ended { run, .. }) = &event;
        {
            let mut runs = self.runs.lock();
            let record = runs.entry(*run).or_insert_with(Record::new);
            match &event {
                // Sent by `Pipeline::run`, on its caller's thread.
                Event::Queued { run, steps, .. } => {
                    record.started = Instant::now();
                    record.observe_resources((self.sampler)());
                    record.span = Some(info_span!(
                        "pipeline run",
                        run = run.0,
                        steps,
                        outcome = tracing::field::Empty,
                    ));
                }
                Event::BatchStarted { .. } => {
                    record.observe_resources((self.sampler)());
                }
                Event::BatchFinished {
                    tokens, resources, ..
                } => {
                    record.observe_resources(*resources);
                    if let Some(usage) = tokens {
                        record.tokens.add(*usage);
                    }
                }
                Event::Started { page, stage, .. } => {
                    if let Some(span) = &record.span {
                        let stage_span = info_span!(
                            parent: span,
                            "pipeline stage",
                            %stage,
                            %page,
                        );
                        record.stages.insert((*page, *stage), stage_span);
                    }
                }
                Event::Finished {
                    page,
                    stage,
                    batch_id,
                    tokens,
                    resources,
                    ..
                } => {
                    record.observe_resources(*resources);
                    // Only add tokens from non-batched steps to avoid double-counting BatchFinished.
                    if batch_id.is_none()
                        && let Some(usage) = tokens
                    {
                        record.tokens.add(*usage);
                    }
                    record.stages.remove(&(*page, *stage));
                }
                Event::Failed {
                    page,
                    stage,
                    reason,
                    ..
                } => {
                    tracing::warn!("a page failed: {reason}");
                    record.stages.remove(&(*page, *stage));
                }
                Event::StageFailed { stage, reason, .. } => {
                    tracing::warn!("stage {stage} stopped: {reason}");
                }
                Event::StageRetrying { .. } => {}
                Event::StageRetried { stage, pages, .. } => {
                    tracing::info!("stage {stage} retried ({} pages)", pages.len());
                }
                Event::Ended { outcome, .. } => {
                    if let Outcome::Failed { reason, .. } = outcome {
                        tracing::warn!("a run failed: {reason}");
                    }
                    record.ended.send_replace(true);
                    // A failed or stopped run leaves stages it never finished.
                    record.stages.clear();
                    if let Some(span) = record.span.take() {
                        span.record(
                            "outcome",
                            match outcome {
                                Outcome::Done => "done",
                                Outcome::Failed { .. } => "failed",
                                Outcome::Stopped => "stopped",
                            },
                        );
                    }
                }
            }
            // Coalesce consecutive retry updates for the same stage so extended
            // rate-limit backoffs never grow a run's event history unboundedly.
            if let Event::StageRetrying { stage, .. } = &event
                && matches!(
                    record.events.last(),
                    Some(Event::StageRetrying { stage: prev, .. }) if prev == stage
                )
            {
                if let Some(last) = record.events.last_mut() {
                    *last = event.clone();
                }
            } else {
                record.events.push(event.clone());
            }
        }
        // No one listening isn't a failure.
        let _ = self.sender.send(event);
    }

    /// Records which project owns `run` before emitting its `Event::Queued`
    /// so broadcast listeners always see the owning project immediately.
    pub(crate) fn register_project(&self, run: RunId, project: ProjectId) {
        let mut runs = self.runs.lock();
        runs.entry(run).or_insert_with(Record::new).project = Some(project);
    }

    pub(crate) fn project_of(&self, run: RunId) -> Option<ProjectId> {
        self.runs.lock().get(&run)?.project
    }

    /// What every run told so far, run by run.
    pub(crate) fn told(&self) -> Vec<Event> {
        let runs = self.runs.lock();
        let mut ids: Vec<RunId> = runs.keys().copied().collect();
        ids.sort();
        ids.into_iter()
            .flat_map(|run| runs[&run].events.clone())
            .collect()
    }

    /// What runs belonging to `project` started at or after `since` told so far.
    pub(crate) fn told_for(&self, project: ProjectId, since: RunId) -> Vec<Event> {
        let runs = self.runs.lock();
        let mut ids: Vec<RunId> = runs
            .iter()
            .filter_map(|(&id, record)| {
                (id >= since && record.project == Some(project)).then_some(id)
            })
            .collect();
        ids.sort();
        ids.into_iter()
            .flat_map(|run| runs[&run].events.clone())
            .collect()
    }

    /// What `run` told so far, once it ended or `wait` is over; `None` for a
    /// run never asked for.
    pub(crate) async fn history(&self, run: RunId, wait: Duration) -> Option<Vec<Event>> {
        let mut ended = self.runs.lock().get(&run)?.ended.subscribe();
        // A run still going when the wait is over is told as it is.
        let _ = tokio::time::timeout(wait, ended.wait_for(|ended| *ended)).await;
        Some(self.runs.lock().get(&run)?.events.clone())
    }
}

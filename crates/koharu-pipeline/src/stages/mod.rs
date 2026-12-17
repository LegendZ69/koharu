//! The stages, each an async function over a task's pages that reads top to
//! bottom: CPU work on blocking threads, the model on the GPU thread through
//! `Task::inference`, and each page's result written as one undo step, so the
//! GPU goes on while a page is read or written. Only each stage knows its
//! models; the scheduler sees a stage through `key`.

pub(crate) mod detect;
pub(crate) mod inpaint;
pub(crate) mod recognize;
pub(crate) mod translate;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::anyhow;
use image::{DynamicImage, GrayImage, Luma};
use koharu_renderer::Renderer;
use koharu_scene::{Block, Content, Edit, LayerId, Op, PageId, Project, ProjectId, Rect, Session};
use kurbo::{BezPath, ParamCurve as _};
use parking_lot::Mutex;
use petgraph::stable_graph::NodeIndex;
use serde_json::{Value, json};
use strum::VariantArray;
use tokio::sync::{OwnedMutexGuard, mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::info_span;

use crate::{
    Event, PipelineConfig, ResourceSample, RunId, Stage, TokenUsage,
    event::{Events, now_ms},
    gpu::{Gpu, Key, Models, Turn},
    scheduler::{Priority, Slot, StepDone},
};

static NEXT_BATCH_ID: AtomicU64 = AtomicU64::new(1);

/// Splits a batch's wall-clock duration evenly across its `count` pages so the
/// per-page durations sum back to `total_ms` without rounding drift.
pub(crate) fn amortize(total_ms: u64, count: usize, index: usize) -> u64 {
    let count = count.max(1) as u64;
    total_ms / count + u64::from((index as u64) < (total_ms % count))
}

/// Per-member timing and token telemetry accumulated while a stage runs.
#[derive(Default)]
pub(crate) struct MemberMetrics {
    pub(crate) started_at: Mutex<Option<Instant>>,
    /// Explicit per-page duration (e.g. amortized batch share), overriding
    /// `started_at.elapsed()` once set.
    pub(crate) elapsed_ms: AtomicU64,
    pub(crate) elapsed_set: AtomicBool,
    pub(crate) queue_wait_ms: AtomicU64,
    pub(crate) inference_ms: AtomicU64,
    pub(crate) batch_id: AtomicU64,
    pub(crate) tokens: Mutex<Option<TokenUsage>>,
    pub(crate) skipped: AtomicBool,
}

impl MemberMetrics {
    pub(crate) fn elapsed_ms(&self) -> u64 {
        if self.elapsed_set.load(Ordering::Relaxed) {
            return self.elapsed_ms.load(Ordering::Relaxed);
        }
        self.started_at
            .lock()
            .map_or(0, |instant| instant.elapsed().as_millis() as u64)
    }

    pub(crate) fn set_elapsed_ms(&self, ms: u64) {
        self.elapsed_ms.store(ms, Ordering::Relaxed);
        self.elapsed_set.store(true, Ordering::Relaxed);
    }

    pub(crate) fn batch_id(&self) -> Option<u64> {
        match self.batch_id.load(Ordering::Relaxed) {
            0 => None,
            id => Some(id),
        }
    }

    pub(crate) fn set_batch_id(&self, id: u64) {
        self.batch_id.store(id, Ordering::Relaxed);
    }

    pub(crate) fn mark_started(&self) {
        let mut started = self.started_at.lock();
        if started.is_none() {
            *started = Some(Instant::now());
        }
    }

    pub(crate) fn add_queue_wait_ms(&self, ms: u64) {
        self.queue_wait_ms.fetch_add(ms, Ordering::Relaxed);
    }

    pub(crate) fn add_inference_ms(&self, ms: u64) {
        self.inference_ms.fetch_add(ms, Ordering::Relaxed);
    }

    pub(crate) fn set_inference_ms(&self, ms: u64) {
        self.inference_ms.store(ms, Ordering::Relaxed);
    }

    pub(crate) fn set_tokens(&self, usage: TokenUsage) {
        *self.tokens.lock() = Some(usage);
    }

    pub(crate) fn set_skipped(&self, skipped: bool) {
        self.skipped.store(skipped, Ordering::Relaxed);
    }

    pub(crate) fn is_skipped(&self) -> bool {
        self.skipped.load(Ordering::Relaxed)
    }
}

/// A page of a run that a task works on.
#[derive(Clone)]
pub(crate) struct Member {
    pub(crate) run: RunId,
    pub(crate) job: NodeIndex,
    pub(crate) page: PageId,
    /// The page's place in its run, from 0, which traces name it by.
    pub(crate) index: usize,
    /// The blocks a run on blocks works on; every block of the page when
    /// `None`.
    pub(crate) blocks: Option<Arc<[LayerId]>>,
    pub(crate) session: Arc<Mutex<Session>>,
    pub(crate) cancel: CancellationToken,
    /// Whether the app was told the stage started on the page, which it's
    /// told once, however many turns the stage takes.
    pub(crate) started: Arc<AtomicBool>,
    /// Whether this step already committed its result (or skipped with no work)
    /// before any run cancellation took effect.
    pub(crate) committed: Arc<AtomicBool>,
    pub(crate) metrics: Arc<MemberMetrics>,
}

impl Member {
    /// The page's scan, decoded, or the region of it the page shows, and the
    /// project it was read from; `None` when the page is gone or has no scan.
    /// Each stage reads the page's scan, so it decodes once for all of them.
    pub(crate) fn scan(&self) -> anyhow::Result<Option<(Project, Arc<DynamicImage>)>> {
        let (project, background) = {
            let session = self.session.lock();
            let project = session.project();
            let Some(background) = project
                .page(self.page)
                .ok()
                .and_then(|page| page.background)
            else {
                return Ok(None);
            };
            (project, background)
        };
        let read = || Ok(self.session.lock().file(&background.file)?);
        let _span = info_span!("decode").entered();
        let decoded = Renderer::get().decoded(background.file, read)?;
        let scan = match background.region {
            // A long strip's pages share its decoding, as they're drawn.
            Some(_) => Arc::new(background.crop(&decoded)),
            None => decoded,
        };
        Ok(Some((project, scan)))
    }

    /// The blocks of `project`'s page the task works on, in reading order,
    /// but those locked or in a locked layer, which a run leaves as they are.
    pub(crate) fn blocks<'p>(&self, project: &'p Project) -> Vec<(LayerId, &'p Block)> {
        let mut blocks = project.blocks(self.page).unwrap_or_default();
        blocks.retain(|(id, _)| project.locked_at(*id).is_none());
        if let Some(only) = &self.blocks {
            blocks.retain(|(id, _)| only.contains(id));
        }
        blocks
    }

    /// Applies the ops `write` makes of the session as it is then, whose
    /// project a layer removed meanwhile isn't in, as one undo step named for
    /// `stage`; nothing once the run stopped.
    pub(crate) async fn apply(
        &self,
        stage: Stage,
        write: impl FnOnce(&Session) -> anyhow::Result<Vec<Op>> + Send + 'static,
    ) -> anyhow::Result<()> {
        let member = self.clone();
        tokio::task::spawn_blocking(move || {
            let _span = info_span!("write", %stage, page = member.index + 1).entered();
            let mut session = member.session.lock();
            if member.cancel.is_cancelled() {
                return Ok(());
            }
            let ops = write(&session)?;
            if !ops.is_empty() {
                session.apply(Edit {
                    label: stage.to_string(),
                    ops,
                })?;
            }
            member.committed.store(true, Ordering::Relaxed);
            Ok(())
        })
        .await?
    }
}

/// Block `id` as `project` holds it when a stage writes, if it's still there
/// and neither it nor a layer it's in is locked: a lock can come on while the
/// stage runs, and the scene refuses a page's whole edit for one locked write.
pub(crate) fn writable(project: &Project, id: LayerId) -> Option<&Block> {
    if project.locked_at(id).is_some() {
        return None;
    }
    match &project.layer(id).ok()?.content {
        Content::Block(block) => Some(block),
        _ => None,
    }
}

/// A stage on one or more pages at once, recognition's on several, and what
/// it reaches: the GPU at its place in line, and the events.
pub(crate) struct Task {
    pub(crate) project: ProjectId,
    pub(crate) stage: Stage,
    pub(crate) members: Vec<Member>,
    pub(crate) priority: Priority,
    pub(crate) gpu: Gpu,
    pub(crate) events: Events,
    /// Reports individual completed or failed members back to the scheduler
    /// before a multi-chunk task finishes.
    pub(crate) progress: mpsc::UnboundedSender<StepDone>,
    /// Optional local-stage admission slot that can be released early once off
    /// the GPU thread (dropping it notifies the scheduler immediately).
    pub(crate) permit: Mutex<Option<Slot>>,
}

/// A stage's failure on one page alone, which its run goes past.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub(crate) struct Failed(pub(crate) anyhow::Error);

/// A stage's end once its run stopped, which isn't a failure.
#[derive(Debug, thiserror::Error)]
#[error("the run stopped")]
pub(crate) struct Stopped;

impl Task {
    /// Drops this task's local-GPU admission slot early (e.g. after a local
    /// LLM has cloned its engine handle and moved off the GPU thread), waking
    /// the scheduler immediately so waiting local stages admit.
    pub(crate) fn release_permit(&self) {
        self.permit.lock().take();
    }

    /// Marks `member` finished (or failed with `reason`) immediately in the
    /// scheduler so UI progress updates and dependent stages (such as inpaint)
    /// can start before the rest of a multi-chunk task completes.
    pub(crate) fn complete_member(&self, member: &Member, reason: Option<String>) {
        let _ = self.progress.send(StepDone {
            run: member.run,
            job: member.job,
            metrics: Arc::clone(&member.metrics),
            reason,
        });
    }

    pub(crate) fn next_batch_id() -> u64 {
        NEXT_BATCH_ID.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn sample_resources(&self) -> ResourceSample {
        self.events.sample_resources()
    }

    pub(crate) fn emit_batch_started(&self, batch_id: u64, members: &[&Member], model: &str) {
        let Some(first) = members.first() else {
            return;
        };
        for member in members {
            member.metrics.set_batch_id(batch_id);
        }
        self.events.send(Event::BatchStarted {
            run: first.run,
            batch_id,
            stage: self.stage,
            pages: members.iter().map(|m| m.page).collect(),
            model: model.to_owned(),
            started_at_ms: now_ms(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_batch_finished(
        &self,
        batch_id: u64,
        members: &[&Member],
        elapsed_ms: u64,
        queue_wait_ms: u64,
        tokens: Option<TokenUsage>,
        split: bool,
    ) {
        let Some(first) = members.first() else {
            return;
        };
        self.events.send(Event::BatchFinished {
            run: first.run,
            batch_id,
            stage: self.stage,
            pages: members.iter().map(|m| m.page).collect(),
            elapsed_ms,
            queue_wait_ms,
            tokens,
            resources: self.sample_resources(),
            split,
        });
    }

    /// `work` on the GPU thread at the task's place in line, with `members`
    /// started then, on their first turn. A stopped run's work is dropped
    /// unrun, and a panicking model fails its run rather than the thread every
    /// model is on.
    pub(crate) async fn inference<T: Send + 'static>(
        &self,
        members: &[&Member],
        work: impl FnOnce(&mut Models) -> anyhow::Result<T> + Send + 'static,
    ) -> anyhow::Result<T> {
        let stage = self.stage;
        let cancels: Vec<CancellationToken> = members.iter().map(|m| m.cancel.clone()).collect();
        let metrics: Vec<Arc<MemberMetrics>> =
            members.iter().map(|m| Arc::clone(&m.metrics)).collect();
        let started = self.started_events(members);
        let pages: Vec<usize> = members.iter().map(|member| member.index + 1).collect();
        let events = self.events.clone();
        let queued = Instant::now();
        let (sender, receiver) = oneshot::channel();
        self.gpu.run(
            Turn::Stage {
                project: self.project,
                priority: self.priority,
            },
            move |models| {
                if cancels.iter().all(CancellationToken::is_cancelled) {
                    return;
                }
                let waited = queued.elapsed();
                let wait_ms = waited.as_millis() as u64;
                for metric in &metrics {
                    metric.mark_started();
                    metric.add_queue_wait_ms(wait_ms);
                }
                let _span = info_span!("inference", %stage, ?pages, waited = ?waited).entered();
                for event in started {
                    events.send(event);
                }
                let inf_start = Instant::now();
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(models)))
                        .unwrap_or_else(|panic| {
                            let message = panic
                                .downcast_ref::<&str>()
                                .map(|message| (*message).to_owned())
                                .or_else(|| panic.downcast_ref::<String>().cloned())
                                .unwrap_or_default();
                            Err(anyhow!("the model panicked: {message}"))
                        });
                let inf_ms = inf_start.elapsed().as_millis() as u64;
                for metric in &metrics {
                    metric.add_inference_ms(inf_ms);
                }
                let _ = sender.send(result);
            },
        );
        receiver.await.map_err(|_| Stopped)?
    }

    /// Tells the app `members` started, for a stage that doesn't wait for the
    /// GPU.
    pub(crate) fn started(&self, members: &[&Member]) {
        for member in members {
            member.metrics.mark_started();
        }
        for event in self.started_events(members) {
            self.events.send(event);
        }
    }

    /// The Started events of `members` not yet started, which are then.
    fn started_events(&self, members: &[&Member]) -> Vec<Event> {
        let ts = now_ms();
        members
            .iter()
            .filter(|member| !member.started.swap(true, Ordering::Relaxed))
            .map(|member| Event::Started {
                run: member.run,
                page: member.page,
                stage: self.stage,
                batch_id: member.metrics.batch_id(),
                started_at_ms: ts,
            })
            .collect()
    }
}

/// What a stage needs besides its pages: the run's settings, its painted
/// area or drawn box, and for a translation, its project's conversation.
pub(crate) struct Inputs {
    pub(crate) config: Arc<PipelineConfig>,
    pub(crate) area: Option<Arc<inpaint::AreaWork>>,
    pub(crate) region: Option<Rect>,
    pub(crate) conversation: Option<OwnedMutexGuard<translate::Conversation>>,
}

/// Runs `task`'s stage; a stopped run's end isn't a failure.
pub(crate) async fn run(task: Task, inputs: Inputs) -> anyhow::Result<()> {
    let config = &inputs.config;
    let result = match task.stage {
        Stage::Detect => detect::detect(&task, config, inputs.region).await,
        Stage::Recognize => recognize::recognize(&task, config).await,
        Stage::Inpaint => inpaint::inpaint(&task, config, inputs.area).await,
        Stage::Translate => {
            let conversation = inputs
                .conversation
                .expect("a translation holds its conversation");
            translate::translate(&task, config, conversation).await
        }
    };
    match result {
        Err(error) if error.is::<Stopped>() => Ok(()),
        result => result,
    }
}

/// The model of Koharu's that `config` has `stage` load; `None` for a hosted
/// translation, which loads none and doesn't wait for the GPU.
pub(crate) fn key(stage: Stage, config: &PipelineConfig) -> Option<Key> {
    let name = match stage {
        Stage::Detect => {
            let detector = &config.detector;
            // With the font model, it's another load.
            match detector.style {
                true => format!("{} reading styles", detector.model),
                false => detector.model.to_string(),
            }
        }
        Stage::Recognize => config.recognizer.model.to_string(),
        Stage::Inpaint => config.inpainter.model.to_string(),
        Stage::Translate => {
            let translator = &config.translator;
            // A `vendor/model` reference: koharu-llm runs only its own
            // vendor's models in this process.
            let (vendor, _) = translator.model.split_once('/')?;
            if vendor != koharu_llm::KOHARU {
                return None;
            }
            // With its projector, it's another load.
            match translator.vision {
                true => format!("{} reading images", translator.model),
                false => translator.model.clone(),
            }
        }
    };
    Some(Key { stage, name })
}

/// Every model of Koharu's that `config` chooses, which a switch of settings
/// keeps.
pub(crate) fn chosen(config: &PipelineConfig) -> impl Iterator<Item = Key> + '_ {
    Stage::VARIANTS
        .iter()
        .filter_map(|&stage| key(stage, config))
}

/// A model's record of what it did, in C2PA's vocabulary.
pub(crate) fn action(action: &str, model: &str, parameters: Option<Value>) -> Value {
    let mut value = json!({
        "action": action,
        "softwareAgent": {"name": model, "version": env!("CARGO_PKG_VERSION")},
        "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
    });
    if let Some(parameters) = parameters {
        value["parameters"] = parameters;
    }
    value
}

/// The pixels of `rect` whose centres `outline` holds, as `Shape::contains`
/// tells them, a row at a time.
pub(crate) fn held(outline: &BezPath, rect: Rect) -> GrayImage {
    let mut lines = BezPath::new();
    kurbo::flatten(outline, 0.1, |element| lines.push(element));
    // Where the outline crosses each row's middle, and which way.
    let mut crossings = vec![Vec::new(); rect.height as usize];
    let row = |y: f64| (y - f64::from(rect.y) - 0.5).ceil().max(0.0) as usize;
    for line in lines.segments() {
        let (start, end) = (line.start(), line.end());
        let (top, bottom, way) = match start.y < end.y {
            true => (start, end, 1),
            false => (end, start, -1),
        };
        for at in row(top.y)..row(bottom.y).min(crossings.len()) {
            let y = f64::from(rect.y) + at as f64 + 0.5;
            let x = top.x + (bottom.x - top.x) * (y - top.y) / (bottom.y - top.y);
            crossings[at].push((x - f64::from(rect.x), way));
        }
    }
    let mut pixels = GrayImage::new(rect.width, rect.height);
    for (y, crossings) in crossings.iter_mut().enumerate() {
        crossings.sort_by(|(left, _), (right, _)| left.total_cmp(right));
        let mut winding = 0;
        for pair in crossings.windows(2) {
            winding += pair[0].1;
            if winding != 0 {
                let column = |x: f64| ((x - 0.5).ceil().max(0.0) as u32).min(rect.width);
                for x in column(pair[0].0)..column(pair[1].0) {
                    pixels.put_pixel(x, y as u32, Luma([255]));
                }
            }
        }
    }
    pixels
}

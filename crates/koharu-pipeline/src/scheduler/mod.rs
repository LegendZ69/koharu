//! The task that owns the runs, so nothing is locked. It admits ready jobs
//! while bounded permits for local-GPU stages are free, running hosted stages
//! (such as hosted LLM translation) and local stages in parallel without
//! artificial stage-by-stage barriers. Calls wait for the GPU thread in its
//! own line, by priority. The stages are known here only by `Stage` and by
//! the model `stages::key` names.

mod run;

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use koharu_scene::{Hash, PageId, ProjectId};
use parking_lot::{Mutex, RwLock};
use petgraph::{
    Direction::{Incoming, Outgoing},
    stable_graph::NodeIndex,
};
use tokio::{
    runtime::Handle,
    sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc},
    task::{self, JoinError, JoinSet},
    time::{self, Instant},
};

use self::run::Job;
pub(crate) use self::run::{Plan, Run};
use crate::{
    Batching, Event, LoadedModel, Outcome, PipelineConfig, RunId, Stage,
    event::Events,
    gpu::{Gpu, Key, Turn},
    stages::{
        self, Failed, Inputs, Member, MemberMetrics, Task,
        translate::{AUTO_MAX_TEXTS, Conversations},
    },
};

/// Pages admitted and not yet written: one reading its input, one on the GPU,
/// one writing its result, so the CPU works beside the GPU without pegging
/// every core and ballooning memory.
const AHEAD: usize = 3;
/// The most pages one recognition call reads.
const RECOGNIZE_PAGES: usize = 8;
/// How long a model no setting uses, one a run brought as Generative Fill's
/// does, stays after a run last ended, as Ollama keeps a model five minutes
/// after its last request, so filling again doesn't load it again.
const KEEP: Duration = Duration::from_secs(5 * 60);

pub(crate) enum Command {
    Run(Run),
    Stop(Option<RunId>),
    StopProject(ProjectId),
    Unload,
    /// The settings changed: unload what nothing uses now.
    Settle,
    Close(ProjectId),
}

/// How a run is asked for, as BigQuery runs a job interactive or batch: an
/// interactive run, on blocks or an area, goes ahead of a batch run on pages.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Mode {
    Interactive,
    Batch,
}

/// A job's place in line; the smallest goes first.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Priority {
    mode: Mode,
    run: RunId,
    page: usize,
    stage: Stage,
}

/// A ready job: its run's place among the runs, and its node.
#[derive(Clone, Copy)]
struct Candidate {
    run: usize,
    job: NodeIndex,
    stage: Stage,
    priority: Priority,
}

/// Incremental completion reported by a running multi-chunk task (such as
/// batched translation) before the task as a whole returns.
pub(crate) struct StepDone {
    pub(crate) run: RunId,
    pub(crate) job: NodeIndex,
    pub(crate) metrics: Arc<MemberMetrics>,
    pub(crate) reason: Option<String>,
}

/// A running task's stage, its jobs with their metrics and start flags, and the
/// page it fails on if none started.
struct Running {
    stage: Stage,
    jobs: Vec<(RunId, NodeIndex, Arc<MemberMetrics>, Arc<AtomicBool>)>,
    page: PageId,
}

pub(crate) struct Scheduler {
    commands: mpsc::UnboundedReceiver<Command>,
    progress_tx: mpsc::UnboundedSender<StepDone>,
    progress_rx: mpsc::UnboundedReceiver<StepDone>,
    events: Events,
    gpu: Gpu,
    config: Arc<RwLock<PipelineConfig>>,
    /// In the order they were asked for.
    runs: Vec<Run>,
    /// A permit for each local-GPU task in flight.
    ahead: Arc<Semaphore>,
    /// Woken when a task drops its `ahead` permit early (e.g. local LLM decode).
    wake: Arc<Notify>,
    tasks: JoinSet<anyhow::Result<()>>,
    running: HashMap<task::Id, Running>,
    conversations: Conversations,
    /// Full-page detections that legitimately produced zero layers, keyed by
    /// `(project, page, background_hash)`, so resumed runs skip them too.
    detected_empty: Arc<Mutex<HashSet<(ProjectId, PageId, Hash)>>>,
    /// When the models no setting uses leave: `KEEP` after a run last ended.
    idle: Option<Instant>,
}

impl Scheduler {
    /// Starts the scheduler and the GPU thread. They end when `shutdown` is
    /// called or every sender the pipeline holds drops.
    pub(crate) fn spawn(
        config: Arc<RwLock<PipelineConfig>>,
        events: Events,
        loaded: Arc<RwLock<Vec<LoadedModel>>>,
        detected_empty: Arc<Mutex<HashSet<(ProjectId, PageId, Hash)>>>,
    ) -> (mpsc::UnboundedSender<Command>, Gpu) {
        let (sender, commands) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let gpu = Gpu::spawn(Handle::current(), loaded);
        let scheduler = Self {
            commands,
            progress_tx,
            progress_rx,
            events,
            gpu: gpu.clone(),
            config,
            runs: Vec::new(),
            ahead: Arc::new(Semaphore::new(AHEAD)),
            wake: Arc::new(Notify::new()),
            tasks: JoinSet::new(),
            running: HashMap::new(),
            conversations: Conversations::default(),
            detected_empty,
            idle: None,
        };
        tokio::spawn(scheduler.run());
        (sender, gpu)
    }

    async fn run(mut self) {
        loop {
            tokio::select! {
                command = self.commands.recv() => match command {
                    Some(command) => self.handle(command),
                    None => break,
                },
                Some(step) = self.progress_rx.recv() => self.complete_step(step),
                Some(joined) = self.tasks.join_next_with_id() => self.done(joined),
                () = self.wake.notified() => {}
                () = time::sleep_until(self.idle.unwrap_or_else(Instant::now)),
                    if self.idle.is_some() =>
                {
                    self.idle = None;
                    self.settle();
                }
            }
            self.admit();
        }
        // The pipeline is gone: what's running stops, and nothing is written.
        for run in &self.runs {
            run.cancel.cancel();
        }
        while self.tasks.join_next().await.is_some() {}
    }

    fn emit(&self, event: Event) {
        self.events.send(event);
    }

    fn handle(&mut self, command: Command) {
        match command {
            Command::Run(run) if run.graph.node_count() == 0 => {
                self.events.end_run(run.id, Outcome::Done);
            }
            Command::Run(run) => self.runs.push(run),
            Command::Stop(target) => {
                // Each stopped task's call waiting for the GPU is dropped unrun.
                let mut stopped = false;
                for run in std::mem::take(&mut self.runs) {
                    if target.is_none_or(|id| id == run.id) {
                        run.cancel.cancel();
                        self.events.end_run(run.id, Outcome::Stopped);
                        stopped = true;
                    } else {
                        self.runs.push(run);
                    }
                }
                if stopped {
                    self.rest();
                }
            }
            Command::StopProject(project) => {
                let mut stopped = false;
                for run in std::mem::take(&mut self.runs) {
                    if run.project == project {
                        run.cancel.cancel();
                        self.events.end_run(run.id, Outcome::Stopped);
                        stopped = true;
                    } else {
                        self.runs.push(run);
                    }
                }
                if stopped {
                    self.rest();
                }
            }
            Command::Unload => self
                .gpu
                .run(Turn::Upkeep, |models| models.retain(&HashSet::new())),
            Command::Settle => self.settle(),
            Command::Close(project) => {
                self.conversations.close(project);
                self.detected_empty
                    .lock()
                    .retain(|(project_id, _, _)| *project_id != project);
            }
        }
    }

    fn done(&mut self, joined: Result<(task::Id, anyhow::Result<()>), JoinError>) {
        // Drain any incremental member completions sent just before the task
        // returned so they keep their exact per-chunk timing and error reasons.
        while let Ok(step) = self.progress_rx.try_recv() {
            self.complete_step(step);
        }
        let (id, result) = joined.unwrap_or_else(|error| (error.id(), Err(error.into())));
        let task = self
            .running
            .remove(&id)
            .expect("every task is recorded when it starts");
        let runs = self.runs.len();
        match result {
            Ok(()) => self.leave(&task, |_, _| None),
            Err(error) => {
                let reason = format!("{} failed: {error:#}", task.stage);
                if error.is::<Failed>() {
                    self.leave(&task, |_, _| Some(&reason));
                } else if task.stage == Stage::Translate {
                    self.fail_translate(&task, &reason);
                } else {
                    self.fail(&task, &reason);
                }
            }
        }
        if self.runs.len() < runs {
            self.rest();
        }
    }

    /// Completes a single member reported incrementally by a running task,
    /// removing its node from the run graph so dependent stages can start right
    /// away and live UI progress updates per batch.
    fn complete_step(&mut self, step: StepDone) {
        let resources = self.events.sample_resources();
        let runs = self.runs.len();
        for mut run in std::mem::take(&mut self.runs) {
            if run.id == step.run
                && let Some(Job { page, stage, .. }) = run.graph.remove_node(step.job)
            {
                if step.reason.is_none() && stage == Stage::Detect && run.region.is_none() {
                    self.record_detection(&run, page);
                }
                let elapsed_ms = step.metrics.elapsed_ms();
                let batch_id = step.metrics.batch_id();
                self.emit(match step.reason.as_deref() {
                    None => Event::Finished {
                        run: step.run,
                        page,
                        stage,
                        batch_id,
                        elapsed_ms,
                        queue_wait_ms: step.metrics.queue_wait_ms.load(Ordering::Relaxed),
                        inference_ms: step.metrics.inference_ms.load(Ordering::Relaxed),
                        tokens: *step.metrics.tokens.lock(),
                        resources,
                        skipped: step.metrics.is_skipped(),
                    },
                    Some(reason) => Event::Failed {
                        run: step.run,
                        page,
                        stage,
                        batch_id,
                        elapsed_ms,
                        reason: reason.to_owned(),
                    },
                });
            }
            if run.graph.node_count() == 0 {
                self.finish_run(run);
            } else {
                self.runs.push(run);
            }
        }
        if self.runs.len() < runs {
            self.rest();
        }
    }

    /// Ends a run whose graph drained, reporting any isolated stage failure
    /// recorded earlier or `Outcome::Done` otherwise.
    fn finish_run(&self, run: Run) {
        let outcome = match run.failure {
            Some((page, stage, reason)) => Outcome::Failed {
                page,
                stage,
                reason,
            },
            None => Outcome::Done,
        };
        self.events.end_run(run.id, outcome);
    }

    /// `task`'s jobs leave their runs, finished or failed for `reason`, and a
    /// run ends with its last.
    fn leave<'a>(&mut self, task: &Running, reason: impl Fn(RunId, NodeIndex) -> Option<&'a str>) {
        let resources = self.events.sample_resources();
        for mut run in std::mem::take(&mut self.runs) {
            for (id, job, metrics, _) in &task.jobs {
                if *id == run.id
                    && let Some(Job { page, stage, .. }) = run.graph.remove_node(*job)
                {
                    let failed = reason(*id, *job);
                    if failed.is_none() && stage == Stage::Detect && run.region.is_none() {
                        self.record_detection(&run, page);
                    }
                    let run = *id;
                    let elapsed_ms = metrics.elapsed_ms();
                    let batch_id = metrics.batch_id();
                    self.emit(match failed {
                        None => Event::Finished {
                            run,
                            page,
                            stage,
                            batch_id,
                            elapsed_ms,
                            queue_wait_ms: metrics.queue_wait_ms.load(Ordering::Relaxed),
                            inference_ms: metrics.inference_ms.load(Ordering::Relaxed),
                            tokens: *metrics.tokens.lock(),
                            resources,
                            skipped: metrics.is_skipped(),
                        },
                        Some(reason) => Event::Failed {
                            run,
                            page,
                            stage,
                            batch_id,
                            elapsed_ms,
                            reason: reason.to_owned(),
                        },
                    });
                }
            }
            if run.graph.node_count() == 0 {
                self.finish_run(run);
            } else {
                self.runs.push(run);
            }
        }
    }

    /// Tracks full-page detections that legitimately found zero layers so
    /// subsequent runs with `skip_completed` don't re-run detection on blank pages.
    fn record_detection(&self, run: &Run, page: PageId) {
        let project = run.session.lock().project();
        let Ok(shown) = project.page(page) else {
            return;
        };
        let mut empty = self.detected_empty.lock();
        empty.retain(|(project_id, page_id, _)| !(*project_id == run.project && *page_id == page));
        if shown.layers.is_empty()
            && let Some(bg) = shown.background
        {
            empty.insert((run.project, page, bg.file));
        }
    }

    /// Stops only `Stage::Translate` in the run(s) `task` worked for, letting
    /// independent stages (`Detect`, `Recognize`, `Inpaint`) finish every page.
    fn fail_translate(&mut self, task: &Running, reason: &str) {
        for mut run in std::mem::take(&mut self.runs) {
            if !task.jobs.iter().any(|(id, _, _, _)| *id == run.id) {
                self.runs.push(run);
                continue;
            }
            let any_started = task.jobs.iter().any(|(id, job, _, started)| {
                *id == run.id && run.graph.contains_node(*job) && started.load(Ordering::Relaxed)
            });
            let mut failed_page = None;
            for (id, job, metrics, started) in &task.jobs {
                if *id != run.id || !run.graph.contains_node(*job) {
                    continue;
                }
                let report = if any_started {
                    started.load(Ordering::Relaxed)
                } else {
                    failed_page.is_none()
                };
                if !report {
                    continue;
                }
                if let Some(Job { page, stage, .. }) = run.graph.remove_node(*job) {
                    failed_page.get_or_insert(page);
                    self.emit(Event::Failed {
                        run: *id,
                        page,
                        stage,
                        batch_id: metrics.batch_id(),
                        elapsed_ms: metrics.elapsed_ms(),
                        reason: reason.to_owned(),
                    });
                }
            }
            let remaining_translate: Vec<NodeIndex> = run
                .graph
                .node_indices()
                .filter(|&idx| run.graph[idx].stage == Stage::Translate)
                .collect();
            let dropped_steps = remaining_translate.len();
            for idx in remaining_translate {
                run.graph.remove_node(idx);
            }
            let failed_page = failed_page.unwrap_or(task.page);
            run.failure
                .get_or_insert_with(|| (failed_page, task.stage, reason.to_owned()));
            if run.graph.node_count() == 0 {
                self.finish_run(run);
            } else {
                self.emit(Event::StageFailed {
                    run: run.id,
                    page: failed_page,
                    stage: task.stage,
                    reason: reason.to_owned(),
                    dropped_steps,
                });
                self.runs.push(run);
            }
        }
    }

    /// The runs `task` worked for end, failed for `reason`.
    fn fail(&mut self, task: &Running, reason: &str) {
        for mut run in std::mem::take(&mut self.runs) {
            if task.jobs.iter().any(|(id, _, _, _)| *id == run.id) {
                run.cancel.cancel();
                for (id, job, metrics, _) in &task.jobs {
                    if *id == run.id
                        && let Some(Job { page, stage, .. }) = run.graph.remove_node(*job)
                    {
                        self.emit(Event::Failed {
                            run: *id,
                            page,
                            stage,
                            batch_id: metrics.batch_id(),
                            elapsed_ms: metrics.elapsed_ms(),
                            reason: reason.to_owned(),
                        });
                    }
                }
                self.events.end_run(
                    run.id,
                    Outcome::Failed {
                        page: task.page,
                        stage: task.stage,
                        reason: reason.to_owned(),
                    },
                );
            } else {
                self.runs.push(run);
            }
        }
    }

    /// A run ended: the models no setting uses leave `KEEP` from now, and
    /// libtorch's cache now, if no run is left.
    fn rest(&mut self) {
        self.idle = Some(Instant::now() + KEEP);
        if self.runs.is_empty() {
            self.gpu.empty_cache();
        }
    }

    /// Unloads the models neither the settings nor a queued run use, once
    /// the GPU's current call ends.
    fn settle(&self) {
        let mut wanted: HashSet<Key> = stages::chosen(&self.config.read()).collect();
        for run in &self.runs {
            wanted.extend(stages::chosen(&run.config));
        }
        self.gpu
            .run(Turn::Upkeep, move |models| models.retain(&wanted));
    }

    /// Consecutive `Translate` nodes starting at `start` whose prior
    /// per-page stages (`Detect`/`Recognize`) have already completed.
    fn translate_chain(run: &Run, start: NodeIndex, limit: usize) -> Vec<NodeIndex> {
        let mut chain = vec![start];
        let mut prev = start;
        while chain.len() < limit {
            let next = run
                .graph
                .neighbors_directed(prev, Outgoing)
                .find(|&candidate| {
                    let node = &run.graph[candidate];
                    node.stage == Stage::Translate
                        && !node.running
                        && run.graph.neighbors_directed(candidate, Incoming).count() == 1
                });
            let Some(next) = next else {
                break;
            };
            chain.push(next);
            prev = next;
        }
        chain
    }

    /// Estimates how many text blocks exist on `chain` using an O(1) snapshot
    /// of the scene project, so `Batching::Auto` can dispatch early when a few
    /// dense pages already hit `AUTO_MAX_TEXTS`.
    fn chain_text_count(run: &Run, chain: &[NodeIndex]) -> usize {
        let project = run.session.lock().project();
        chain
            .iter()
            .map(|&idx| {
                let page = run.graph[idx].page;
                project.blocks(page).map_or(0, |blocks| blocks.len())
            })
            .sum()
    }

    /// Whether a ready `Translate` head `job` has enough consecutive ready pages
    /// to dispatch now without waiting for the entire run's `Detect`/`Recognize`.
    fn translate_batch_ready(run: &Run, job: NodeIndex, pending_ocr: bool) -> bool {
        let batching = run.config.translator.batching;
        let target = batching.stream_target();
        if target <= 1 || !pending_ocr {
            return true;
        }
        let chain = Self::translate_chain(run, job, target);
        if chain.len() >= target {
            return true;
        }
        // For `Auto`, also dispatch early if the consecutive ready pages already
        // reached the text cap (so dense pages don't wait unnecessarily).
        if matches!(batching, Batching::Auto)
            && Self::chain_text_count(run, &chain) >= AUTO_MAX_TEXTS
        {
            return true;
        }
        // Check if there are no remaining `Detect`/`Recognize` jobs on pages
        // after the tail of the chain (i.e. this is the final trailing chunk).
        let tail_page = run.graph[*chain.last().expect("non-empty chain")].index;
        let more_ocr_ahead = run.graph.node_weights().any(|node| {
            matches!(node.stage, Stage::Detect | Stage::Recognize) && node.index > tail_page
        });
        !more_ocr_ahead
    }

    fn translate_candidates(&self, first: Candidate) -> Vec<Candidate> {
        let run = &self.runs[first.run];
        let batching = run.config.translator.batching;
        let limit = match batching {
            // In `Auto`, cap each admitted task to a responsive streaming chunk
            // while OCR is still running, or pack all remaining ready pages once
            // OCR is done (auto_chunks still respects exact model token budgets).
            Batching::Auto => {
                let pending_ocr = run
                    .graph
                    .node_weights()
                    .any(|job| matches!(job.stage, Stage::Detect | Stage::Recognize));
                if pending_ocr {
                    batching.stream_target()
                } else {
                    usize::MAX
                }
            }
            _ => batching.limit(),
        };
        if limit <= 1 {
            return vec![first];
        }
        Self::translate_chain(run, first.job, limit)
            .into_iter()
            .map(|job| {
                let node = &run.graph[job];
                Candidate {
                    run: first.run,
                    job,
                    stage: Stage::Translate,
                    priority: Priority {
                        mode: run.mode,
                        run: run.id,
                        page: node.index,
                        stage: Stage::Translate,
                    },
                }
            })
            .collect()
    }

    /// The ready jobs not yet started. A project's translation isn't ready
    /// while another holds its conversation, or while multi-page batching waits
    /// for its streaming window of `Detect`/`Recognize` jobs to finish. Other
    /// stages (`Detect`, `Recognize`, `Inpaint`) run freely in parallel without
    /// waiting for `Translate`.
    fn ready(&self) -> Vec<Candidate> {
        self.runs
            .iter()
            .enumerate()
            .flat_map(|(at, run)| {
                let pending_ocr = run
                    .graph
                    .node_weights()
                    .any(|job| matches!(job.stage, Stage::Detect | Stage::Recognize));
                run.graph.externals(Incoming).filter_map(move |job| {
                    let node = &run.graph[job];
                    let held = node.stage == Stage::Translate
                        && (self.conversations.busy(run.project)
                            || !Self::translate_batch_ready(run, job, pending_ocr));
                    (!node.running && !held).then_some(Candidate {
                        run: at,
                        job,
                        stage: node.stage,
                        priority: Priority {
                            mode: run.mode,
                            run: run.id,
                            page: node.index,
                            stage: node.stage,
                        },
                    })
                })
            })
            .collect()
    }

    fn admit(&mut self) {
        loop {
            let ready = self.ready();
            // A stage with no model of Koharu's to load (hosted translation)
            // doesn't wait for the local GPU, so it launches immediately in
            // parallel with Detect/Recognize/Inpaint.
            let hosted = ready
                .iter()
                .filter(|candidate| {
                    stages::key(candidate.stage, &self.runs[candidate.run].config).is_none()
                })
                .min_by_key(|candidate| candidate.priority);
            if let Some(&hosted) = hosted {
                let chosen = if hosted.stage == Stage::Translate {
                    self.translate_candidates(hosted)
                } else {
                    vec![hosted]
                };
                self.start(chosen, None);
                continue;
            }
            let Some(&first) = ready.iter().min_by_key(|candidate| candidate.priority) else {
                return;
            };
            let Ok(permit) = Arc::clone(&self.ahead).try_acquire_owned() else {
                return;
            };
            let mut chosen = if first.stage == Stage::Translate {
                self.translate_candidates(first)
            } else {
                vec![first]
            };
            if first.stage == Stage::Recognize {
                let model = stages::key(first.stage, &self.runs[first.run].config);
                let mut others: Vec<Candidate> = ready
                    .iter()
                    .filter(|other| {
                        other.stage == Stage::Recognize
                            && other.priority != first.priority
                            && stages::key(other.stage, &self.runs[other.run].config) == model
                    })
                    .copied()
                    .collect();
                others.sort_by_key(|other| other.priority);
                chosen.extend(others.into_iter().take(RECOGNIZE_PAGES - 1));
            }
            self.start(chosen, Some(permit));
        }
    }

    fn start(&mut self, chosen: Vec<Candidate>, permit: Option<OwnedSemaphorePermit>) {
        let members: Vec<Member> = chosen
            .iter()
            .map(|candidate| {
                let run = &mut self.runs[candidate.run];
                let job = &mut run.graph[candidate.job];
                job.running = true;
                Member {
                    run: run.id,
                    job: candidate.job,
                    page: job.page,
                    index: job.index,
                    blocks: job.blocks.clone(),
                    session: Arc::clone(&run.session),
                    cancel: run.cancel.clone(),
                    started: Default::default(),
                    metrics: Arc::new(MemberMetrics::default()),
                }
            })
            .collect();
        let first = chosen[0];
        let run = &self.runs[first.run];
        let inputs = Inputs {
            config: Arc::clone(&run.config),
            area: run.area.clone(),
            region: run.region,
            conversation: (first.stage == Stage::Translate).then(|| {
                self.conversations
                    .lock(run.project)
                    .expect("a translation is ready only while its conversation is free")
            }),
        };
        let running = Running {
            stage: first.stage,
            jobs: members
                .iter()
                .map(|member| {
                    (
                        member.run,
                        member.job,
                        Arc::clone(&member.metrics),
                        Arc::clone(&member.started),
                    )
                })
                .collect(),
            page: members[0].page,
        };
        let task = Task {
            stage: first.stage,
            members,
            priority: first.priority,
            gpu: self.gpu.clone(),
            events: self.events.clone(),
            progress: self.progress_tx.clone(),
            permit: Mutex::new(permit),
            wake: Arc::clone(&self.wake),
        };
        let handle = self.tasks.spawn(async move { stages::run(task, inputs).await });
        self.running.insert(handle.id(), running);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use koharu_scene::{Edit, Meta, Session};
    use serde_json::json;

    use super::*;
    use crate::{Target, stages::translate::AUTO_STREAM_PAGES};

    #[test]
    fn interactive_runs_go_first_then_the_oldest_page_in_stage_order() {
        let pages = Priority {
            mode: Mode::Batch,
            run: RunId(0),
            page: 0,
            stage: Stage::Detect,
        };
        let interactive = Priority {
            mode: Mode::Interactive,
            run: RunId(1),
            page: 3,
            stage: Stage::Translate,
        };
        let later = Priority { page: 1, ..pages };
        let next_stage = Priority {
            stage: Stage::Recognize,
            ..pages
        };
        assert!(interactive < pages && pages < next_stage && next_stage < later);
    }

    #[test]
    fn auto_batching_streams_first_chunk_without_waiting_for_all_pages() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(dir.path().join("test.khr"), Meta::default())?;
        let page_count = AUTO_STREAM_PAGES + 6;
        let ops = (0..page_count)
            .map(|i| {
                serde_json::from_value(json!({
                    "op": "add_page",
                    "index": i,
                    "size": {"width": 100, "height": 100}
                }))
            })
            .collect::<Result<Vec<_>, _>>()?;
        session.apply(Edit {
            label: "pages".to_owned(),
            ops,
        })?;
        let project = session.project();
        let stages = BTreeSet::from([Stage::Detect, Stage::Recognize, Stage::Translate]);
        let plan = Plan::new(&project, &Target::Project, &stages)?;
        let mut config = PipelineConfig::default();
        config.translator.batching = Batching::Auto;
        let mut run = Run::new(
            RunId(0),
            Arc::new(Mutex::new(session)),
            project.id(),
            config,
            plan,
        );

        // Complete Detect + Recognize ONLY for the first AUTO_STREAM_PAGES pages,
        // leaving the remaining 6 pages' Detect + Recognize still pending.
        let remove = |run: &mut Run, page_index: usize, stage: Stage| {
            let idx = run
                .graph
                .node_indices()
                .find(|&n| run.graph[n].index == page_index && run.graph[n].stage == stage)
                .expect("node");
            run.graph.remove_node(idx);
        };
        for i in 0..AUTO_STREAM_PAGES {
            remove(&mut run, i, Stage::Detect);
            remove(&mut run, i, Stage::Recognize);
        }

        let head = run
            .graph
            .node_indices()
            .find(|&n| run.graph[n].index == 0 && run.graph[n].stage == Stage::Translate)
            .expect("translate head");

        // Even though pages 6..12 still have pending Detect & Recognize, Auto
        // batching MUST be ready to start translating pages 0..6 immediately!
        assert!(
            Scheduler::translate_batch_ready(&run, head, true),
            "Auto batching must not stall on remaining pages' Detect/Recognize"
        );
        assert_eq!(
            Scheduler::translate_chain(&run, head, AUTO_STREAM_PAGES).len(),
            AUTO_STREAM_PAGES
        );
        Ok(())
    }

    #[tokio::test]
    async fn local_stages_stay_ready_ahead_of_translation_without_throttling() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(dir.path().join("test.khr"), Meta::default())?;
        let page_count = 24;
        let ops = (0..page_count)
            .map(|i| {
                serde_json::from_value(json!({
                    "op": "add_page",
                    "index": i,
                    "size": {"width": 100, "height": 100}
                }))
            })
            .collect::<Result<Vec<_>, _>>()?;
        session.apply(Edit {
            label: "pages".to_owned(),
            ops,
        })?;
        let project = session.project();
        let stages = BTreeSet::from([
            Stage::Detect,
            Stage::Recognize,
            Stage::Inpaint,
            Stage::Translate,
        ]);
        let plan = Plan::new(&project, &Target::Project, &stages)?;
        let mut run = Run::new(
            RunId(0),
            Arc::new(Mutex::new(session)),
            project.id(),
            PipelineConfig::default(),
            plan,
        );
        // Complete Detect + Recognize on page 0 and Detect on the last page while
        // Translate(0) is still pending (or running).
        let remove = |run: &mut Run, page_index: usize, stage: Stage| {
            let idx = run
                .graph
                .node_indices()
                .find(|&n| run.graph[n].index == page_index && run.graph[n].stage == stage)
                .expect("node");
            run.graph.remove_node(idx);
        };
        remove(&mut run, 0, Stage::Detect);
        remove(&mut run, 0, Stage::Recognize);
        remove(&mut run, page_count - 1, Stage::Detect);

        let (_cmd_tx, commands) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let gpu = Gpu::spawn(Handle::current(), Arc::new(RwLock::new(Vec::new())));
        let mut scheduler = Scheduler {
            commands,
            progress_tx,
            progress_rx,
            events: Events::new(Arc::new(crate::ResourceSample::default)),
            gpu: gpu.clone(),
            config: Arc::new(RwLock::new(PipelineConfig::default())),
            runs: vec![run],
            ahead: Arc::new(Semaphore::new(AHEAD)),
            wake: Arc::new(Notify::new()),
            tasks: JoinSet::new(),
            running: HashMap::new(),
            conversations: Conversations::default(),
            detected_empty: Arc::default(),
            idle: None,
        };
        // Hold the project's conversation as if Translate(0) were in flight.
        let _guard = scheduler
            .conversations
            .lock(project.id())
            .expect("conversation free");
        let ready: Vec<(usize, Stage)> = scheduler
            .ready()
            .into_iter()
            .map(|c| (c.priority.page, c.stage))
            .collect();
        // Translate(0) is held while its conversation is busy, but Detect/Recognize/Inpaint
        // on pages far ahead (including the last page) remain ready without waiting.
        assert!(!ready.contains(&(0, Stage::Translate)));
        assert!(ready.contains(&(0, Stage::Inpaint)));
        assert!(ready.contains(&(page_count - 2, Stage::Detect)));
        assert!(ready.contains(&(page_count - 1, Stage::Recognize)));
        assert!(ready.contains(&(page_count - 1, Stage::Inpaint)));
        gpu.shutdown();
        Ok(())
    }

    #[test]
    fn amortize_preserves_batch_total_without_drift() {
        let parts: Vec<u64> = (0..6).map(|i| stages::amortize(26_500, 6, i)).collect();
        assert_eq!(parts.iter().sum::<u64>(), 26_500);
        assert!(parts.iter().all(|&p| (4_416..=4_417).contains(&p)));
        assert_eq!(stages::amortize(0, 4, 0), 0);
        assert_eq!(stages::amortize(1_234, 1, 0), 1_234);
    }

    #[tokio::test]
    async fn fatal_translation_error_stops_only_translation_while_other_stages_finish()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(dir.path().join("test.khr"), Meta::default())?;
        let ops = (0..4)
            .map(|i| {
                serde_json::from_value(json!({
                    "op": "add_page",
                    "index": i,
                    "size": {"width": 100, "height": 100}
                }))
            })
            .collect::<Result<Vec<_>, _>>()?;
        session.apply(Edit {
            label: "pages".to_owned(),
            ops,
        })?;
        let project = session.project();
        let page_ids: Vec<PageId> = project.pages().map(|p| p.id).collect();
        let stages = BTreeSet::from([
            Stage::Detect,
            Stage::Recognize,
            Stage::Inpaint,
            Stage::Translate,
        ]);
        let plan = Plan::new(&project, &Target::Project, &stages)?;
        let mut run = Run::new(
            RunId(0),
            Arc::new(Mutex::new(session)),
            project.id(),
            PipelineConfig::default(),
            plan,
        );
        let find_node = |run: &Run, page_index: usize, stage: Stage| {
            run.graph
                .node_indices()
                .find(|&n| run.graph[n].index == page_index && run.graph[n].stage == stage)
                .expect("node")
        };

        // Simulate pages 0 and 1 finished Detect+Recognize; page 0 already succeeded Translate,
        // page 1 started Translate and hit 402 Payment Required, while pages 2 and 3 still have
        // Detect, Recognize, Inpaint, Translate pending and pages 0..1 still have Inpaint pending.
        for i in 0..2 {
            let d = find_node(&run, i, Stage::Detect);
            run.graph.remove_node(d);
            let r = find_node(&run, i, Stage::Recognize);
            run.graph.remove_node(r);
        }
        let t0 = find_node(&run, 0, Stage::Translate);
        let t1 = find_node(&run, 1, Stage::Translate);
        let t2 = find_node(&run, 2, Stage::Translate);
        // Page 0's translation completed incrementally before page 1 failed.
        run.graph.remove_node(t0);

        let (_cmd_tx, commands) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let gpu = Gpu::spawn(Handle::current(), Arc::new(RwLock::new(Vec::new())));
        let events = Events::new(Arc::new(crate::ResourceSample::default));
        let mut scheduler = Scheduler {
            commands,
            progress_tx,
            progress_rx,
            events: events.clone(),
            gpu: gpu.clone(),
            config: Arc::new(RwLock::new(PipelineConfig::default())),
            runs: vec![run],
            ahead: Arc::new(Semaphore::new(AHEAD)),
            wake: Arc::new(Notify::new()),
            tasks: JoinSet::new(),
            running: HashMap::new(),
            conversations: Conversations::default(),
            detected_empty: Arc::default(),
            idle: None,
        };

        let running_task = Running {
            stage: Stage::Translate,
            jobs: vec![
                (
                    RunId(0),
                    t0,
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
                ),
                (
                    RunId(0),
                    t1,
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
                ),
                // Unstarted trailing chunk member in the same task must be dropped, not marked failed.
                (
                    RunId(0),
                    t2,
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(false)),
                ),
            ],
            page: page_ids[0],
        };

        scheduler.fail_translate(&running_task, "translate failed: 402 Payment Required");

        // The run must stay alive and uncancelled so Detect, Recognize, and Inpaint finish.
        assert_eq!(scheduler.runs.len(), 1);
        assert!(!scheduler.runs[0].cancel.is_cancelled());
        assert!(
            !scheduler.runs[0]
                .graph
                .node_weights()
                .any(|job| job.stage == Stage::Translate),
            "no Translate nodes should remain after fatal translation error"
        );
        assert!(
            scheduler.runs[0]
                .graph
                .node_weights()
                .any(|job| job.stage == Stage::Detect)
        );
        assert!(
            scheduler.runs[0]
                .graph
                .node_weights()
                .any(|job| job.stage == Stage::Inpaint)
        );

        let told = events.told();
        // Only page 1 (actually started & still in graph) emitted Event::Failed.
        let failed_pages: Vec<PageId> = told
            .iter()
            .filter_map(|event| match event {
                Event::Failed { page, stage, .. } if *stage == Stage::Translate => Some(*page),
                _ => None,
            })
            .collect();
        assert_eq!(failed_pages, vec![page_ids[1]]);
        // StageFailed reports the failed page (page 1, NOT page 0) and 2 dropped pages (pages 2 & 3).
        assert!(told.iter().any(|event| matches!(
            event,
            Event::StageFailed {
                page,
                stage: Stage::Translate,
                dropped_steps: 2,
                ..
            } if *page == page_ids[1]
        )));
        assert!(
            !told
                .iter()
                .any(|event| matches!(event, Event::Ended { .. }))
        );

        // Drain all remaining independent Detect/Recognize/Inpaint jobs via `leave`.
        let remaining: Vec<(RunId, NodeIndex, Arc<MemberMetrics>, Arc<AtomicBool>)> = scheduler
            .runs[0]
            .graph
            .node_indices()
            .map(|idx| {
                (
                    RunId(0),
                    idx,
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
                )
            })
            .collect();
        scheduler.leave(
            &Running {
                stage: Stage::Inpaint,
                jobs: remaining,
                page: page_ids[0],
            },
            |_, _| None,
        );

        // Once all remaining independent stages complete, the run ends with Outcome::Failed
        // pointing at the failed translation page (page 1).
        assert!(scheduler.runs.is_empty());
        let final_events = events.told();
        assert!(matches!(
            final_events.last(),
            Some(Event::Ended {
                outcome: Outcome::Failed {
                    page,
                    stage: Stage::Translate,
                    reason,
                },
                ..
            }) if *page == page_ids[1] && reason.contains("402")
        ));

        gpu.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn fatal_translation_error_in_translate_only_run_ends_immediately() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(dir.path().join("test.khr"), Meta::default())?;
        let ops = (0..3)
            .map(|i| {
                serde_json::from_value(json!({
                    "op": "add_page",
                    "index": i,
                    "size": {"width": 100, "height": 100}
                }))
            })
            .collect::<Result<Vec<_>, _>>()?;
        session.apply(Edit {
            label: "pages".to_owned(),
            ops,
        })?;
        let project = session.project();
        let page_ids: Vec<PageId> = project.pages().map(|p| p.id).collect();
        let stages = BTreeSet::from([Stage::Translate]);
        let plan = Plan::new(&project, &Target::Project, &stages)?;
        let run = Run::new(
            RunId(0),
            Arc::new(Mutex::new(session)),
            project.id(),
            PipelineConfig::default(),
            plan,
        );
        let t0 = run
            .graph
            .node_indices()
            .find(|&n| run.graph[n].index == 0)
            .expect("node");

        let (_cmd_tx, commands) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let gpu = Gpu::spawn(Handle::current(), Arc::new(RwLock::new(Vec::new())));
        let events = Events::new(Arc::new(crate::ResourceSample::default));
        let mut scheduler = Scheduler {
            commands,
            progress_tx,
            progress_rx,
            events: events.clone(),
            gpu: gpu.clone(),
            config: Arc::new(RwLock::new(PipelineConfig::default())),
            runs: vec![run],
            ahead: Arc::new(Semaphore::new(AHEAD)),
            wake: Arc::new(Notify::new()),
            tasks: JoinSet::new(),
            running: HashMap::new(),
            conversations: Conversations::default(),
            detected_empty: Arc::default(),
            idle: None,
        };

        // Model connection failed before any page started (`started == false`).
        scheduler.fail_translate(
            &Running {
                stage: Stage::Translate,
                jobs: vec![(
                    RunId(0),
                    t0,
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(false)),
                )],
                page: page_ids[0],
            },
            "translate failed: missing API key",
        );

        assert!(scheduler.runs.is_empty());
        let told = events.told();
        assert!(matches!(
            told.last(),
            Some(Event::Ended {
                outcome: Outcome::Failed {
                    page,
                    stage: Stage::Translate,
                    reason,
                },
                ..
            }) if *page == page_ids[0] && reason.contains("missing API key")
        ));
        gpu.shutdown();
        Ok(())
    }
}

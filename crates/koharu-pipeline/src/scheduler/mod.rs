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
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use koharu_runtime::HardwareConfig;
use koharu_scene::{LayerId, PageId, ProjectId, Rect, Session};
use parking_lot::{Mutex, RwLock};
use petgraph::{
    Direction::{Incoming, Outgoing},
    stable_graph::NodeIndex,
};
use tokio::{
    runtime::Handle,
    sync::{mpsc, oneshot},
    task::{self, JoinError, JoinSet},
    time::{self, Instant},
};

use self::run::{HaltedStage, Job, SavedJob, page_has_detected_layers};
pub(crate) use self::run::{Plan, Run};
use crate::{
    Batching, Event, LoadedModel, Outcome, PipelineConfig, RunId, Stage,
    event::{Events, now_ms},
    gpu::{Gpu, Key, Turn},
    stages::{
        self, Failed, Inputs, Member, MemberMetrics, Task,
        inpaint::AreaWork,
        translate::{
            Conversations, MAX_PARALLEL_TRANSLATE, auto_stream_max_texts, auto_stream_pages,
        },
    },
};

/// Reference-counted map of full-page batch `(page, stage)` steps currently
/// queued or running per project, shared with [`crate::Pipeline`] so
/// `skip_completed` runs do not duplicate in-flight work.
pub(crate) type ActiveSteps = Arc<Mutex<HashMap<ProjectId, HashMap<(PageId, Stage), usize>>>>;

/// Default pages admitted and not yet written globally across all local-GPU
/// stages (matching upstream koharu-rs/koharu's `AHEAD = 3`; overridable via
/// `[hardware].max_in_flight_pages`).
#[cfg(test)]
const AHEAD: usize = koharu_runtime::DEFAULT_MAX_IN_FLIGHT_PAGES as usize;
/// The most pages one recognition call reads.
const RECOGNIZE_PAGES: usize = 8;

pub(crate) enum Command {
    Run(Run),
    Retry {
        run: RunId,
        reply: oneshot::Sender<crate::Result<Option<RunId>>>,
    },
    Stop(Option<RunId>),
    StopProject(ProjectId),
    Unload,
    /// The settings changed: unload what nothing uses now.
    Settle,
    /// `[hardware]` changed: re-apply live GPU/scheduler tuning.
    HardwareChanged,
    Close(ProjectId),
}

/// How a run is asked for, as BigQuery runs a job interactive or batch: an
/// interactive run, on blocks or an area, goes ahead of a batch run on pages.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Mode {
    Interactive,
    Batch,
}

/// A job's place in line within a mode/project; the smallest goes first.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Priority {
    pub(crate) mode: Mode,
    pub(crate) run: RunId,
    pub(crate) page: usize,
    pub(crate) stage: Stage,
}

#[derive(Clone, Copy)]
enum SlotKind {
    Batch(ProjectId, Stage),
    Interactive(Stage),
}

/// Tracks local-GPU tasks currently admitted globally, per project, and per
/// stage so default mode strictly respects the global `AHEAD` cap while
/// `parallel_stages` grants distinct pipeline stages concurrent lanes.
#[derive(Default)]
struct InFlight {
    state: Mutex<InFlightState>,
}

#[derive(Default)]
struct InFlightState {
    batch: HashMap<ProjectId, usize>,
    stages: HashMap<Stage, usize>,
    interactive: usize,
}

impl InFlight {
    fn batch_counts(&self) -> HashMap<ProjectId, usize> {
        self.state.lock().batch.clone()
    }

    fn stage_counts(&self) -> HashMap<Stage, usize> {
        self.state.lock().stages.clone()
    }

    fn total(&self) -> usize {
        let state = self.state.lock();
        state.interactive + state.batch.values().sum::<usize>()
    }

    fn acquire_batch(self: &Arc<Self>, project: ProjectId, stage: Stage) -> Slot {
        let mut state = self.state.lock();
        *state.batch.entry(project).or_insert(0) += 1;
        *state.stages.entry(stage).or_insert(0) += 1;
        Slot {
            in_flight: Arc::clone(self),
            kind: SlotKind::Batch(project, stage),
        }
    }

    fn acquire_interactive(self: &Arc<Self>, stage: Stage) -> Slot {
        let mut state = self.state.lock();
        state.interactive += 1;
        *state.stages.entry(stage).or_insert(0) += 1;
        Slot {
            in_flight: Arc::clone(self),
            kind: SlotKind::Interactive(stage),
        }
    }
}

/// RAII local-stage admission slot held for the lifetime of a local task.
pub(crate) struct Slot {
    in_flight: Arc<InFlight>,
    kind: SlotKind,
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut state = self.in_flight.state.lock();
        let stage = match self.kind {
            SlotKind::Batch(project, stage) => {
                if let Some(count) = state.batch.get_mut(&project) {
                    if *count <= 1 {
                        state.batch.remove(&project);
                    } else {
                        *count -= 1;
                    }
                }
                stage
            }
            SlotKind::Interactive(stage) => {
                state.interactive = state.interactive.saturating_sub(1);
                stage
            }
        };
        if let Some(count) = state.stages.get_mut(&stage) {
            if *count <= 1 {
                state.stages.remove(&stage);
            } else {
                *count -= 1;
            }
        }
    }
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
    pub(crate) page: PageId,
    pub(crate) stage: Stage,
    pub(crate) metrics: Arc<MemberMetrics>,
    pub(crate) reason: Option<String>,
}

/// A running task's stage, its jobs with their metrics, start flags, and
/// commit flags, and the page it fails on if none started.
struct Running {
    stage: Stage,
    jobs: Vec<(
        RunId,
        NodeIndex,
        PageId,
        Arc<MemberMetrics>,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
    )>,
    page: PageId,
}

/// Exact failed and unfinished steps saved when a run ends with failures, so
/// retrying continues strictly from what failed without restarting completed
/// stages or pages.
struct RetryRecord {
    project: ProjectId,
    session: Arc<Mutex<Session>>,
    mode: Mode,
    area: Option<Arc<AreaWork>>,
    region: Option<Rect>,
    jobs: Vec<SavedJob>,
}

pub(crate) struct Scheduler {
    commands: mpsc::UnboundedReceiver<Command>,
    progress_tx: mpsc::UnboundedSender<StepDone>,
    progress_rx: mpsc::UnboundedReceiver<StepDone>,
    events: Events,
    gpu: Gpu,
    config: Arc<RwLock<PipelineConfig>>,
    hardware: Arc<RwLock<HardwareConfig>>,
    next: Arc<AtomicU64>,
    /// In the order they were asked for.
    runs: Vec<Run>,
    /// Tracks admitted local-GPU tasks per project within the global `AHEAD` cap.
    in_flight: Arc<InFlight>,
    /// Round-robin admission order across open projects.
    last_admitted: HashMap<ProjectId, u64>,
    admit_seq: u64,
    tasks: JoinSet<anyhow::Result<()>>,
    running: HashMap<task::Id, Running>,
    conversations: Conversations,
    active_steps: ActiveSteps,
    retryable: HashMap<RunId, RetryRecord>,
    /// When the models no setting uses leave: `KEEP` after a run last ended.
    idle: Option<Instant>,
}

impl Scheduler {
    /// Starts the scheduler and the GPU thread. They end when `shutdown` is
    /// called or every sender the pipeline holds drops.
    pub(crate) fn spawn(
        config: Arc<RwLock<PipelineConfig>>,
        hardware: Arc<RwLock<HardwareConfig>>,
        events: Events,
        loaded: Arc<RwLock<Vec<LoadedModel>>>,
        next: Arc<AtomicU64>,
        active_steps: ActiveSteps,
    ) -> (mpsc::UnboundedSender<Command>, Gpu) {
        let (sender, commands) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let gpu = Gpu::spawn(Handle::current(), loaded, Arc::clone(&hardware));
        let scheduler = Self {
            commands,
            progress_tx,
            progress_rx,
            events,
            gpu: gpu.clone(),
            config,
            hardware,
            next,
            runs: Vec::new(),
            in_flight: Arc::default(),
            last_admitted: HashMap::new(),
            admit_seq: 0,
            tasks: JoinSet::new(),
            running: HashMap::new(),
            conversations: Conversations::default(),
            active_steps,
            retryable: HashMap::new(),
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

    fn ahead(&self) -> usize {
        self.hardware.read().resolved_max_in_flight_pages()
    }

    fn parallel_stages(&self) -> bool {
        self.hardware.read().parallel_stages
    }

    /// Global local-stage admission cap: exact `ahead()` when `parallel_stages`
    /// is off (preserving upstream Koharu defaults & preset limits). When
    /// `parallel_stages` is on, allows at most 1 additional lane per distinct
    /// secondary local stage (`ahead() + 2`, capped at 16) because local vision
    /// stages still execute one call at a time on the single `koharu-pipeline-gpu`
    /// thread (per `koharu-pipeline` docs); multiplying `ahead()` by 3 only
    /// piled up decoded pages, CPU decode/fill contention, and multi-second GPU
    /// queue waits.
    fn local_in_flight_cap(&self) -> usize {
        let ahead = self.ahead();
        if self.parallel_stages() {
            ahead.saturating_add(2).min(16)
        } else {
            ahead
        }
    }

    /// Concurrent translation conversation slots allowed for `run`: always 1
    /// when `parallel_stages` is off, when running a local model, or when
    /// running a unified whole-chapter batch (`All`, `Halving`, or Official
    /// Batch API); up to `MAX_PARALLEL_TRANSLATE` for hosted real-time batches.
    fn translate_concurrency(&self, run: &Run) -> usize {
        if !self.parallel_stages() {
            return 1;
        }
        if stages::key(Stage::Translate, &run.config).is_some() {
            return 1;
        }
        let translator = &run.config.translator;
        if translator.uses_official_batch_api_sync() {
            return 1;
        }
        match translator.batching {
            Batching::Single | Batching::Auto | Batching::Custom { .. } => MAX_PARALLEL_TRANSLATE,
            Batching::Halving | Batching::All => 1,
        }
    }

    fn keep_alive(&self) -> Duration {
        Duration::from_secs(self.hardware.read().resolved_model_keep_alive_secs())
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
            Command::Retry { run, reply } => {
                let result = self.retry_run(run);
                let _ = reply.send(result);
            }
            Command::Stop(target) => {
                // Drain completed incremental steps first so finished work is
                // recorded before we snapshot remaining unfinished steps.
                while let Ok(step) = self.progress_rx.try_recv() {
                    self.complete_step(step);
                }
                // Each stopped task's call waiting for the GPU is dropped unrun,
                // while unfinished steps are saved so the user can resume cleanly.
                let mut stopped = false;
                for run in std::mem::take(&mut self.runs) {
                    if target.is_none_or(|id| id == run.id) {
                        self.stop_and_save_run(run);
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
                while let Ok(step) = self.progress_rx.try_recv() {
                    self.complete_step(step);
                }
                let mut stopped = false;
                for run in std::mem::take(&mut self.runs) {
                    if run.project == project {
                        self.stop_and_save_run(run);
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
            Command::HardwareChanged => {
                self.gpu.apply_hardware();
                if self.idle.is_some() {
                    self.idle = Some(Instant::now() + self.keep_alive());
                }
            }
            Command::Close(project) => {
                self.conversations.close(project);
                self.retryable.retain(|_, record| record.project != project);
                self.active_steps.lock().remove(&project);
                self.last_admitted.remove(&project);
            }
        }
    }

    fn is_full_page_batch(run: &Run, blocks: &Option<Arc<[LayerId]>>) -> bool {
        run.mode == Mode::Batch && run.area.is_none() && run.region.is_none() && blocks.is_none()
    }

    fn add_active_step(&self, project: ProjectId, page: PageId, stage: Stage) {
        let mut active = self.active_steps.lock();
        *active
            .entry(project)
            .or_default()
            .entry((page, stage))
            .or_insert(0) += 1;
    }

    fn remove_active_step(&self, project: ProjectId, page: PageId, stage: Stage) {
        let mut active = self.active_steps.lock();
        let Some(steps) = active.get_mut(&project) else {
            return;
        };
        if let Some(count) = steps.get_mut(&(page, stage)) {
            if *count <= 1 {
                steps.remove(&(page, stage));
            } else {
                *count -= 1;
            }
        }
        if steps.is_empty() {
            active.remove(&project);
        }
    }

    fn clear_run_active_steps(&self, run: &Run) {
        if run.mode != Mode::Batch || run.area.is_some() || run.region.is_some() {
            return;
        }
        for job in run.graph.node_weights() {
            if job.blocks.is_none() {
                self.remove_active_step(run.project, job.page, job.stage);
            }
        }
    }

    /// Cancels `run`, emits `Outcome::Stopped`, and snapshots every remaining
    /// unfinished (plus any halted/failed) step into `self.retryable` so
    /// resuming continues strictly from what did not finish.
    fn stop_and_save_run(&mut self, mut run: Run) {
        self.clear_run_active_steps(&run);
        run.cancel.cancel();
        let mut already_committed: HashSet<(PageId, Stage)> = HashSet::new();
        for task in self.running.values() {
            for (run_id, _, page, metrics, _, committed) in &task.jobs {
                if *run_id == run.id && (committed.load(Ordering::Relaxed) || metrics.is_skipped())
                {
                    if task.stage == Stage::Detect && run.region.is_none() {
                        Self::record_detection_for(&run.session, *page);
                    }
                    already_committed.insert((*page, task.stage));
                }
            }
        }
        let mut saved = run.take_retry_jobs();
        for idx in run.graph.node_indices().collect::<Vec<_>>() {
            if let Some(Job {
                page,
                index,
                stage,
                blocks,
                ..
            }) = run.graph.remove_node(idx)
            {
                if already_committed.contains(&(page, stage)) {
                    continue;
                }
                saved.push(SavedJob {
                    page,
                    index,
                    stage,
                    blocks,
                    was_failed: false,
                });
            }
        }
        if !saved.is_empty() {
            saved.sort_by_key(|job| (job.index, job.stage));
            self.retryable.insert(
                run.id,
                RetryRecord {
                    project: run.project,
                    session: Arc::clone(&run.session),
                    mode: run.mode,
                    area: run.area.clone(),
                    region: run.region,
                    jobs: saved,
                },
            );
        }
        self.events.end_run(run.id, Outcome::Stopped);
    }

    /// Retries a live run's halted stage(s) in-place without restarting
    /// independent stages, or starts a continuation run containing strictly
    /// the failed and unfinished steps of an ended failed run.
    fn retry_run(&mut self, run_id: RunId) -> crate::Result<Option<RunId>> {
        if let Some(pos) = self.runs.iter().position(|run| run.id == run_id) {
            let latest_config = Arc::new(self.config.read().clone());
            self.runs[pos].config = latest_config;
            let halted = std::mem::take(&mut self.runs[pos].halted);
            if halted.is_empty() {
                return Ok(Some(run_id));
            }
            let project_id = self.runs[pos].project;
            let is_batch = self.runs[pos].mode == Mode::Batch
                && self.runs[pos].area.is_none()
                && self.runs[pos].region.is_none();
            let project = self.runs[pos].session.lock().project();
            let mut active_to_add: Vec<(PageId, Stage)> = Vec::new();
            let mut events_to_emit: Vec<Event> = Vec::new();

            for (stage, entry) in halted {
                let mut dedup: HashMap<PageId, SavedJob> = HashMap::new();
                for job in entry.jobs {
                    if project.page(job.page).is_err() {
                        continue;
                    }
                    let blocks = match job.blocks {
                        None => None,
                        Some(list) => {
                            let kept: Vec<LayerId> = list
                                .iter()
                                .copied()
                                .filter(|id| project.layer(*id).is_ok())
                                .collect();
                            if kept.is_empty() {
                                continue;
                            }
                            Some(Arc::from(kept))
                        }
                    };
                    dedup
                        .entry(job.page)
                        .and_modify(|existing| {
                            existing.was_failed |= job.was_failed;
                            existing.index = existing.index.min(job.index);
                            if existing.blocks.is_some() && blocks.is_none() {
                                existing.blocks = None;
                            }
                        })
                        .or_insert(SavedJob {
                            page: job.page,
                            index: job.index,
                            stage,
                            blocks,
                            was_failed: job.was_failed,
                        });
                }
                let mut kept: Vec<SavedJob> = dedup.into_values().collect();
                kept.sort_by_key(|job| job.index);
                let retried_failed = kept.iter().filter(|job| job.was_failed).count();
                let restored_steps = kept.iter().filter(|job| !job.was_failed).count();
                let pages: Vec<PageId> = kept.iter().map(|job| job.page).collect();
                let run = &mut self.runs[pos];
                let mut prev_translate = None;
                for saved in kept {
                    if is_batch && saved.blocks.is_none() {
                        active_to_add.push((saved.page, saved.stage));
                    }
                    let page = saved.page;
                    let node = run.graph.add_node(Job {
                        page,
                        index: saved.index,
                        stage: saved.stage,
                        blocks: saved.blocks,
                        running: false,
                    });
                    if saved.stage != Stage::Detect
                        && let Some(detect) = run.graph.node_indices().find(|&idx| {
                            idx != node
                                && run.graph[idx].page == page
                                && run.graph[idx].stage == Stage::Detect
                        })
                    {
                        run.graph.add_edge(detect, node, ());
                    }
                    if saved.stage == Stage::Translate {
                        if let Some(recognize) = run.graph.node_indices().find(|&idx| {
                            idx != node
                                && run.graph[idx].page == page
                                && run.graph[idx].stage == Stage::Recognize
                        }) {
                            run.graph.add_edge(recognize, node, ());
                        }
                        if let Some(prev) = prev_translate.replace(node) {
                            run.graph.add_edge(prev, node, ());
                        }
                    }
                }
                events_to_emit.push(Event::StageRetried {
                    run: run_id,
                    stage,
                    pages,
                    retried_failed,
                    restored_steps,
                });
            }

            self.runs[pos].failure = None;
            for (page, stage) in active_to_add {
                self.add_active_step(project_id, page, stage);
            }
            for event in events_to_emit {
                self.emit(event);
            }
            return Ok(Some(run_id));
        }

        let Some(record) = self.retryable.remove(&run_id) else {
            return Ok(None);
        };
        let config = self.config.read().clone();
        let project = record.session.lock().project();
        let plan = Plan::from_saved_jobs(
            &project,
            record.mode,
            record.area,
            record.region,
            &record.jobs,
        );
        if plan.steps() == 0 {
            return Ok(None);
        }
        let new_id = RunId(self.next.fetch_add(1, Ordering::Relaxed));
        self.events.register_project(new_id, record.project);
        for (page, stage) in plan.full_page_steps() {
            self.add_active_step(record.project, page, stage);
        }
        self.emit(Event::Queued {
            run: new_id,
            pages: plan.page_ids(),
            stages: plan.stages(),
            stage_steps: plan.stage_steps(),
            page_stages: plan.page_stages(),
            steps: plan.steps(),
            started_at_ms: now_ms(),
        });
        let run = Run::new(new_id, record.session, record.project, config, plan);
        self.runs.push(run);
        Ok(Some(new_id))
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
        // If a sibling task already committed before another failure ended the
        // run, prune it from the saved retry record so Retry won't re-run it.
        for (run_id, _, page, metrics, _, committed) in &task.jobs {
            if !self.runs.iter().any(|r| r.id == *run_id)
                && (committed.load(Ordering::Relaxed) || metrics.is_skipped())
                && let Some(record) = self.retryable.get_mut(run_id)
            {
                if task.stage == Stage::Detect && record.region.is_none() {
                    Self::record_detection_for(&record.session, *page);
                }
                record
                    .jobs
                    .retain(|job| !(job.page == *page && job.stage == task.stage));
                if record.jobs.is_empty() {
                    self.retryable.remove(run_id);
                }
            }
        }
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
        let mut handled_active = false;
        for mut run in std::mem::take(&mut self.runs) {
            if run.id == step.run {
                handled_active = true;
            }
            if run.id == step.run
                && let Some(Job {
                    page,
                    index,
                    stage,
                    blocks,
                    ..
                }) = run.graph.remove_node(step.job)
            {
                if Self::is_full_page_batch(&run, &blocks) {
                    self.remove_active_step(run.project, page, stage);
                }
                if step.reason.is_none() && stage == Stage::Detect && run.region.is_none() {
                    Self::record_detection_for(&run.session, page);
                }
                if step.reason.is_some() {
                    run.failed_jobs.push(SavedJob {
                        page,
                        index,
                        stage,
                        blocks,
                        was_failed: true,
                    });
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
        if !handled_active
            && step.reason.is_none()
            && let Some(record) = self.retryable.get_mut(&step.run)
        {
            if step.stage == Stage::Detect && record.region.is_none() {
                Self::record_detection_for(&record.session, step.page);
            }
            record
                .jobs
                .retain(|job| !(job.page == step.page && job.stage == step.stage));
            if record.jobs.is_empty() {
                self.retryable.remove(&step.run);
            }
        }
        if self.runs.len() < runs {
            self.rest();
        }
    }

    /// Ends a run whose graph drained, saving any failed or halted steps for
    /// exact retry and reporting any isolated stage failure recorded earlier.
    fn finish_run(&mut self, mut run: Run) {
        let mut saved = run.take_retry_jobs();
        if !saved.is_empty() {
            saved.sort_by_key(|job| (job.index, job.stage));
            self.retryable.insert(
                run.id,
                RetryRecord {
                    project: run.project,
                    session: Arc::clone(&run.session),
                    mode: run.mode,
                    area: run.area.clone(),
                    region: run.region,
                    jobs: saved,
                },
            );
        }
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
            for (id, job, _, metrics, _, _) in &task.jobs {
                if *id == run.id
                    && let Some(Job {
                        page,
                        index,
                        stage,
                        blocks,
                        ..
                    }) = run.graph.remove_node(*job)
                {
                    if Self::is_full_page_batch(&run, &blocks) {
                        self.remove_active_step(run.project, page, stage);
                    }
                    let failed = reason(*id, *job);
                    if failed.is_none() && stage == Stage::Detect && run.region.is_none() {
                        Self::record_detection_for(&run.session, page);
                    }
                    if failed.is_some() {
                        run.failed_jobs.push(SavedJob {
                            page,
                            index,
                            stage,
                            blocks,
                            was_failed: true,
                        });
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

    /// Persists full-page detections that legitimately found zero layout layers
    /// so subsequent runs with `skip_completed` skip blank pages across restarts.
    fn record_detection_for(session: &Arc<Mutex<Session>>, page: PageId) {
        let mut session = session.lock();
        let project = session.project();
        let Ok(shown) = project.page(page) else {
            return;
        };
        let sig = if !page_has_detected_layers(&project, page) {
            shown.background.map(|bg| (bg.file, bg.region))
        } else {
            None
        };
        if let Err(error) = session.set_detected_empty(page, sig) {
            tracing::warn!("failed to persist detected_empty for {page}: {error:#}");
        }
    }

    /// Stops only `Stage::Translate` in the run(s) `task` worked for, letting
    /// independent stages (`Detect`, `Recognize`, `Inpaint`) finish every page
    /// while saving the failed and remaining `Translate` steps for exact retry.
    fn fail_translate(&mut self, task: &Running, reason: &str) {
        for mut run in std::mem::take(&mut self.runs) {
            if !task.jobs.iter().any(|(id, ..)| *id == run.id) {
                self.runs.push(run);
                continue;
            }
            let any_started = task.jobs.iter().any(|(id, job, _, _, started, _)| {
                *id == run.id && run.graph.contains_node(*job) && started.load(Ordering::Relaxed)
            });
            let mut failed_page = None;
            let mut halted_jobs: Vec<SavedJob> = Vec::new();
            // Fold any earlier per-page Translate failures in this run so an
            // in-place Retry resumes every unfinished Translate page together.
            let mut remaining_failed = Vec::new();
            for job in std::mem::take(&mut run.failed_jobs) {
                if job.stage == Stage::Translate {
                    halted_jobs.push(job);
                } else {
                    remaining_failed.push(job);
                }
            }
            run.failed_jobs = remaining_failed;
            if let Some(existing) = run.halted.remove(&Stage::Translate) {
                halted_jobs.extend(existing.jobs);
            }

            for (id, job, _, metrics, started, _) in &task.jobs {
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
                if let Some(Job {
                    page,
                    index,
                    stage,
                    blocks,
                    ..
                }) = run.graph.remove_node(*job)
                {
                    if Self::is_full_page_batch(&run, &blocks) {
                        self.remove_active_step(run.project, page, stage);
                    }
                    failed_page.get_or_insert(page);
                    halted_jobs.push(SavedJob {
                        page,
                        index,
                        stage,
                        blocks,
                        was_failed: true,
                    });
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
                if let Some(Job {
                    page,
                    index,
                    stage,
                    blocks,
                    ..
                }) = run.graph.remove_node(idx)
                {
                    if Self::is_full_page_batch(&run, &blocks) {
                        self.remove_active_step(run.project, page, stage);
                    }
                    halted_jobs.push(SavedJob {
                        page,
                        index,
                        stage,
                        blocks,
                        was_failed: false,
                    });
                }
            }
            if !halted_jobs.is_empty() {
                halted_jobs.sort_by_key(|job| (job.index, job.stage));
                run.halted
                    .insert(Stage::Translate, HaltedStage { jobs: halted_jobs });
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

    /// The runs `task` worked for end, failed for `reason`, saving every failed
    /// and unfinished step for exact retry.
    fn fail(&mut self, task: &Running, reason: &str) {
        for mut run in std::mem::take(&mut self.runs) {
            if task.jobs.iter().any(|(id, ..)| *id == run.id) {
                run.cancel.cancel();
                let mut saved = run.take_retry_jobs();
                for (id, job, _, metrics, _, _) in &task.jobs {
                    if *id == run.id
                        && let Some(Job {
                            page,
                            index,
                            stage,
                            blocks,
                            ..
                        }) = run.graph.remove_node(*job)
                    {
                        if Self::is_full_page_batch(&run, &blocks) {
                            self.remove_active_step(run.project, page, stage);
                        }
                        saved.push(SavedJob {
                            page,
                            index,
                            stage,
                            blocks,
                            was_failed: true,
                        });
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
                for idx in run.graph.node_indices().collect::<Vec<_>>() {
                    if let Some(Job {
                        page,
                        index,
                        stage,
                        blocks,
                        ..
                    }) = run.graph.remove_node(idx)
                    {
                        if Self::is_full_page_batch(&run, &blocks) {
                            self.remove_active_step(run.project, page, stage);
                        }
                        saved.push(SavedJob {
                            page,
                            index,
                            stage,
                            blocks,
                            was_failed: false,
                        });
                    }
                }
                if !saved.is_empty() {
                    saved.sort_by_key(|job| (job.index, job.stage));
                    self.retryable.insert(
                        run.id,
                        RetryRecord {
                            project: run.project,
                            session: Arc::clone(&run.session),
                            mode: run.mode,
                            area: run.area.clone(),
                            region: run.region,
                            jobs: saved,
                        },
                    );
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

    /// A run ended: the models no setting uses leave `keep_alive` from now, and
    /// libtorch's cache now, if no run is left.
    fn rest(&mut self) {
        self.idle = Some(Instant::now() + self.keep_alive());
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

    /// Whether another active run on the same project still holds a
    /// prerequisite stage (`Detect` or `Recognize`) for `(page, stage)`.
    fn blocked_by_other_run(&self, run_idx: usize, page: PageId, stage: Stage) -> bool {
        if stage == Stage::Detect || self.runs.len() <= 1 {
            return false;
        }
        let project = self.runs[run_idx].project;
        self.runs.iter().enumerate().any(|(other_idx, other)| {
            other_idx != run_idx
                && other.project == project
                && other.graph.node_weights().any(|w| {
                    w.page == page
                        && (w.stage == Stage::Detect
                            || (stage == Stage::Translate && w.stage == Stage::Recognize))
                })
        })
    }

    /// Consecutive `Translate` nodes starting at `start` whose prior
    /// per-page stages (`Detect`/`Recognize`) have already completed.
    fn translate_chain(&self, run_idx: usize, start: NodeIndex, limit: usize) -> Vec<NodeIndex> {
        let run = &self.runs[run_idx];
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
                        && !self.blocked_by_other_run(run_idx, node.page, Stage::Translate)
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
    fn translate_batch_ready(&self, run_idx: usize, job: NodeIndex, pending_ocr: bool) -> bool {
        let run = &self.runs[run_idx];
        let translator = &run.config.translator;
        let uses_batch_api = translator.uses_official_batch_api_sync();
        let batching = translator.batching;
        let target = if uses_batch_api {
            usize::MAX
        } else if matches!(batching, Batching::Auto) {
            auto_stream_pages(translator)
        } else {
            batching.stream_target()
        };
        if target <= 1 || !pending_ocr {
            return true;
        }
        let chain = self.translate_chain(run_idx, job, target);
        if chain.len() >= target {
            return true;
        }
        // For `Auto`, also dispatch early if the consecutive ready pages already
        // reached the active provider's per-request text/schema cap (e.g. 64 for
        // Vertex AI / Gemini native `response_schema`, 200 for other providers).
        if !uses_batch_api
            && matches!(batching, Batching::Auto)
            && Self::chain_text_count(run, &chain) >= auto_stream_max_texts(translator)
        {
            return true;
        }
        // Check if there are no remaining `Detect`/`Recognize` jobs on pages
        // after the tail of the chain (in this run or a sibling run on the same project).
        let tail_page = run.graph[*chain.last().expect("non-empty chain")].index;
        let more_ocr_ahead = run.graph.node_weights().any(|node| {
            matches!(node.stage, Stage::Detect | Stage::Recognize) && node.index > tail_page
        }) || run.graph.node_weights().any(|node| {
            node.stage == Stage::Translate
                && node.index > tail_page
                && self.blocked_by_other_run(run_idx, node.page, Stage::Translate)
        });
        !more_ocr_ahead
    }

    fn translate_candidates(&self, first: Candidate) -> Vec<Candidate> {
        let run = &self.runs[first.run];
        let translator = &run.config.translator;
        let limit = if translator.uses_official_batch_api_sync() {
            usize::MAX
        } else {
            match translator.batching {
                // In `Auto`, cap each admitted task to a responsive streaming chunk
                // while OCR is still running, or pack all remaining ready pages once
                // OCR is done (auto_chunks still respects exact model token budgets).
                Batching::Auto => {
                    let pending_ocr = self.runs.iter().any(|other| {
                        other.project == run.project
                            && other
                                .graph
                                .node_weights()
                                .any(|job| matches!(job.stage, Stage::Detect | Stage::Recognize))
                    });
                    if pending_ocr {
                        auto_stream_pages(translator)
                    } else {
                        usize::MAX
                    }
                }
                batching => batching.limit(),
            }
        };
        if limit <= 1 {
            return vec![first];
        }
        self.translate_chain(first.run, first.job, limit)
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
        let pending_ocr_projects: HashSet<ProjectId> = self
            .runs
            .iter()
            .filter(|run| {
                run.graph
                    .node_weights()
                    .any(|job| matches!(job.stage, Stage::Detect | Stage::Recognize))
            })
            .map(|run| run.project)
            .collect();
        self.runs
            .iter()
            .enumerate()
            .flat_map(|(at, run)| {
                let pending_ocr = pending_ocr_projects.contains(&run.project);
                let translate_limit = self.translate_concurrency(run);
                let parallel_translate = translate_limit > 1;
                run.graph.node_indices().filter_map(move |job| {
                    let node = &run.graph[job];
                    if node.running {
                        return None;
                    }
                    let mut incoming = run.graph.neighbors_directed(job, Incoming);
                    let deps_ready = if parallel_translate && node.stage == Stage::Translate {
                        // Allow the next unstarted translation chunk to start in
                        // parallel once its prior page's Translate node is already
                        // running and its own Detect/Recognize edges have drained.
                        incoming.all(|pred| {
                            let pred_node = &run.graph[pred];
                            pred_node.stage == Stage::Translate && pred_node.running
                        })
                    } else {
                        incoming.next().is_none()
                    };
                    if !deps_ready {
                        return None;
                    }
                    let blocked = self.blocked_by_other_run(at, node.page, node.stage);
                    let held = node.stage == Stage::Translate
                        && (self
                            .conversations
                            .busy_with_limit(run.project, translate_limit)
                            || !self.translate_batch_ready(at, job, pending_ocr));
                    (!blocked && !held).then_some(Candidate {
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

    /// Selects the next ready local `Mode::Batch` candidate fairly across all
    /// open projects. When `parallel_stages` is off, strictly honors upstream
    /// `AHEAD` and priority order; when on, distributes slots across distinct
    /// ready stages (`Detect`, `Recognize`, `Inpaint`) and beyond `ahead()`
    /// admits only stages with zero active tasks so local vision work never
    /// over-buffers decoded pages behind the single GPU thread.
    fn next_batch_candidate(&self, ready: &[Candidate]) -> Option<Candidate> {
        let parallel = self.parallel_stages();
        let base_cap = self.ahead();
        let total = self.in_flight.total();
        if total >= self.local_in_flight_cap() {
            return None;
        }
        let in_flight = self.in_flight.batch_counts();
        let stage_counts = self.in_flight.stage_counts();

        if parallel {
            let only_idle_stage = total >= base_cap;
            let mut best_per_project_stage: HashMap<(ProjectId, Stage), Candidate> = HashMap::new();
            for &candidate in ready
                .iter()
                .filter(|candidate| candidate.priority.mode == Mode::Batch)
            {
                let active_for_stage = stage_counts.get(&candidate.stage).copied().unwrap_or(0);
                if only_idle_stage {
                    if active_for_stage > 0 {
                        continue;
                    }
                } else if active_for_stage >= base_cap {
                    continue;
                }
                let project = self.runs[candidate.run].project;
                best_per_project_stage
                    .entry((project, candidate.stage))
                    .and_modify(|existing| {
                        if candidate.priority < existing.priority {
                            *existing = candidate;
                        }
                    })
                    .or_insert(candidate);
            }
            return best_per_project_stage
                .into_iter()
                .min_by_key(|&((project, stage), candidate)| {
                    (
                        stage_counts.get(&stage).copied().unwrap_or(0),
                        in_flight.get(&project).copied().unwrap_or(0),
                        self.last_admitted.get(&project).copied().unwrap_or(0),
                        candidate.priority,
                    )
                })
                .map(|(_, candidate)| candidate);
        }

        let mut best_per_project: HashMap<ProjectId, Candidate> = HashMap::new();
        for &candidate in ready
            .iter()
            .filter(|candidate| candidate.priority.mode == Mode::Batch)
        {
            let project = self.runs[candidate.run].project;
            best_per_project
                .entry(project)
                .and_modify(|existing| {
                    if candidate.priority < existing.priority {
                        *existing = candidate;
                    }
                })
                .or_insert(candidate);
        }

        best_per_project
            .into_iter()
            .min_by_key(|&(project, candidate)| {
                (
                    in_flight.get(&project).copied().unwrap_or(0),
                    self.last_admitted.get(&project).copied().unwrap_or(0),
                    candidate.priority,
                )
            })
            .map(|(_, candidate)| candidate)
    }

    /// Expands `first` into its batch of same-run jobs (`Translate` chains or
    /// `Recognize` batches). Keeping OCR batches within a single run ensures
    /// per-window batch telemetry and failure/cancellation isolation.
    fn group_candidates(&self, first: Candidate, ready: &[Candidate]) -> Vec<Candidate> {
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
                    other.run == first.run
                        && other.stage == Stage::Recognize
                        && other.priority != first.priority
                        && stages::key(other.stage, &self.runs[other.run].config) == model
                })
                .copied()
                .collect();
            others.sort_by_key(|other| other.priority);
            chosen.extend(others.into_iter().take(RECOGNIZE_PAGES - 1));
        }
        chosen
    }

    fn admit(&mut self) {
        loop {
            let ready = self.ready();
            // A stage with no model of Koharu's to load (hosted translation)
            // doesn't wait for the local GPU, so it launches immediately in
            // parallel across every project alongside Detect/Recognize/Inpaint.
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

            if self.in_flight.total() >= self.local_in_flight_cap() {
                return;
            }

            // Interactive local work goes ahead of batch work whenever a global
            // admission slot is free, matching upstream koharu-rs/koharu.
            if let Some(&first) = ready
                .iter()
                .filter(|candidate| candidate.priority.mode == Mode::Interactive)
                .min_by_key(|candidate| candidate.priority)
            {
                let slot = self.in_flight.acquire_interactive(first.stage);
                let chosen = self.group_candidates(first, &ready);
                self.start(chosen, Some(slot));
                continue;
            }

            let Some(first) = self.next_batch_candidate(&ready) else {
                return;
            };
            let project = self.runs[first.run].project;
            self.admit_seq += 1;
            self.last_admitted.insert(project, self.admit_seq);
            let slot = self.in_flight.acquire_batch(project, first.stage);
            let chosen = self.group_candidates(first, &ready);
            self.start(chosen, Some(slot));
        }
    }

    fn start(&mut self, chosen: Vec<Candidate>, permit: Option<Slot>) {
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
                    committed: Default::default(),
                    metrics: Arc::new(MemberMetrics::default()),
                }
            })
            .collect();
        let first = chosen[0];
        let translate_limit = self.translate_concurrency(&self.runs[first.run]);
        let run = &self.runs[first.run];
        let inputs = Inputs {
            config: Arc::clone(&run.config),
            area: run.area.clone(),
            region: run.region,
            conversation: (first.stage == Stage::Translate).then(|| {
                self.conversations
                    .lock_with_limit(run.project, translate_limit)
                    .expect("a translation is ready only while a conversation slot is free")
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
                        member.page,
                        Arc::clone(&member.metrics),
                        Arc::clone(&member.started),
                        Arc::clone(&member.committed),
                    )
                })
                .collect(),
            page: members[0].page,
        };
        let task = Task {
            project: run.project,
            stage: first.stage,
            members,
            priority: first.priority,
            gpu: self.gpu.clone(),
            events: self.events.clone(),
            progress: self.progress_tx.clone(),
        };
        let handle = self.tasks.spawn(async move {
            // The page leaves the flight when its task ends, however it ends.
            let _permit = permit;
            stages::run(task, inputs).await
        });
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

    fn test_scheduler(runs: Vec<Run>) -> (Scheduler, Gpu, Events) {
        let (_cmd_tx, commands) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let hardware = Arc::new(RwLock::new(HardwareConfig::default()));
        let gpu = Gpu::spawn(
            Handle::current(),
            Arc::new(RwLock::new(Vec::new())),
            Arc::clone(&hardware),
        );
        let events = Events::new(Arc::new(crate::ResourceSample::default));
        let scheduler = Scheduler {
            commands,
            progress_tx,
            progress_rx,
            events: events.clone(),
            gpu: gpu.clone(),
            config: Arc::new(RwLock::new(PipelineConfig::default())),
            hardware,
            next: Arc::new(AtomicU64::new(10)),
            runs,
            in_flight: Arc::default(),
            last_admitted: HashMap::new(),
            admit_seq: 0,
            tasks: JoinSet::new(),
            running: HashMap::new(),
            conversations: Conversations::default(),
            active_steps: Arc::default(),
            retryable: HashMap::new(),
            idle: None,
        };
        (scheduler, gpu, events)
    }

    #[tokio::test]
    async fn auto_batching_streams_first_chunk_without_waiting_for_all_pages() -> anyhow::Result<()>
    {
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

        let (scheduler, gpu, _) = test_scheduler(vec![run]);
        // Even though pages 6..12 still have pending Detect & Recognize, Auto
        // batching MUST be ready to start translating pages 0..6 immediately!
        assert!(
            scheduler.translate_batch_ready(0, head, true),
            "Auto batching must not stall on remaining pages' Detect/Recognize"
        );
        assert_eq!(
            scheduler.translate_chain(0, head, AUTO_STREAM_PAGES).len(),
            AUTO_STREAM_PAGES
        );
        gpu.shutdown();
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

        let (mut scheduler, gpu, _) = test_scheduler(vec![run]);
        // Hold the project's conversation as if Translate(0) were in flight.
        let _guard = scheduler
            .conversations
            .lock_with_limit(project.id(), 1)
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
    async fn fatal_translation_error_stops_only_translation_and_retries_only_unfinished_translate()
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

        let (mut scheduler, gpu, events) = test_scheduler(vec![run]);

        let running_task = Running {
            stage: Stage::Translate,
            jobs: vec![
                (
                    RunId(0),
                    t0,
                    page_ids[0],
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
                    Arc::new(AtomicBool::new(true)),
                ),
                (
                    RunId(0),
                    t1,
                    page_ids[1],
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
                    Arc::new(AtomicBool::new(false)),
                ),
                // Unstarted trailing chunk member in the same task must be dropped, not marked failed.
                (
                    RunId(0),
                    t2,
                    page_ids[2],
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(false)),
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
        let remaining: Vec<_> = scheduler.runs[0]
            .graph
            .node_indices()
            .map(|idx| {
                (
                    RunId(0),
                    idx,
                    scheduler.runs[0].graph[idx].page,
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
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

        // Retrying the ended run must start a continuation containing ONLY Translate
        // on pages 1..=3 (never restarting page 0 or Detect/Recognize/Inpaint).
        let retried = scheduler.retry_run(RunId(0))?.expect("continuation run");
        assert_ne!(retried, RunId(0));
        assert_eq!(scheduler.runs.len(), 1);
        let mut nodes: Vec<(PageId, Stage)> = scheduler.runs[0]
            .graph
            .node_weights()
            .map(|j| (j.page, j.stage))
            .collect();
        nodes.sort_by_key(|(p, s)| (page_ids.iter().position(|id| id == p), *s));
        assert_eq!(
            nodes,
            vec![
                (page_ids[1], Stage::Translate),
                (page_ids[2], Stage::Translate),
                (page_ids[3], Stage::Translate),
            ]
        );

        gpu.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn live_retry_resumes_halted_stage_in_place_without_restarting_other_stages()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(dir.path().join("live.khr"), Meta::default())?;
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
        // Pages 0 and 1 finished Detect+Recognize; page 0 finished Translate; page 1 failed Translate.
        for i in 0..2 {
            let d = find_node(&run, i, Stage::Detect);
            run.graph.remove_node(d);
            let r = find_node(&run, i, Stage::Recognize);
            run.graph.remove_node(r);
        }
        let t0 = find_node(&run, 0, Stage::Translate);
        let t1 = find_node(&run, 1, Stage::Translate);
        run.graph.remove_node(t0);

        let (mut scheduler, gpu, events) = test_scheduler(vec![run]);
        scheduler.fail_translate(
            &Running {
                stage: Stage::Translate,
                jobs: vec![(
                    RunId(0),
                    t1,
                    page_ids[1],
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
                    Arc::new(AtomicBool::new(false)),
                )],
                page: page_ids[1],
            },
            "translate failed: status 402 Payment Required",
        );

        // User switches model and retries while Detect/Recognize/Inpaint are still running!
        scheduler.config.write().translator.model = "google/gemini-2.5-flash".to_owned();
        let resumed = scheduler.retry_run(RunId(0))?;
        assert_eq!(resumed, Some(RunId(0)));
        assert_eq!(scheduler.runs.len(), 1);
        assert_eq!(
            scheduler.runs[0].config.translator.model,
            "google/gemini-2.5-flash"
        );
        assert!(scheduler.runs[0].failure.is_none());

        // Translate nodes restored ONLY for pages 1..=3 (not page 0), with page 1 immediately ready
        // and pages 2..=3 still waiting on their pending Detect/Recognize nodes.
        let translate_pages: Vec<PageId> = scheduler.runs[0]
            .graph
            .node_weights()
            .filter(|j| j.stage == Stage::Translate)
            .map(|j| j.page)
            .collect();
        assert_eq!(translate_pages.len(), 3);
        assert!(!translate_pages.contains(&page_ids[0]));
        assert!(translate_pages.contains(&page_ids[1]));
        assert!(translate_pages.contains(&page_ids[2]));
        assert!(translate_pages.contains(&page_ids[3]));

        let ready: Vec<(usize, Stage)> = scheduler
            .ready()
            .into_iter()
            .map(|c| (c.priority.page, c.stage))
            .collect();
        assert!(ready.contains(&(1, Stage::Translate)));
        assert!(!ready.contains(&(2, Stage::Translate)));

        assert!(events.told().iter().any(|event| matches!(
            event,
            Event::StageRetried {
                run: RunId(0),
                stage: Stage::Translate,
                retried_failed: 1,
                restored_steps: 2,
                pages,
            } if *pages == vec![page_ids[1], page_ids[2], page_ids[3]]
        )));

        gpu.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn mid_run_failure_retry_continues_from_failed_step_without_restarting_done_stages()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(dir.path().join("mid.khr"), Meta::default())?;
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
        let remove = |run: &mut Run, page_index: usize, stage: Stage| {
            let idx = run
                .graph
                .node_indices()
                .find(|&n| run.graph[n].index == page_index && run.graph[n].stage == stage)
                .expect("node");
            run.graph.remove_node(idx);
        };
        // Page 0 completed all 4 stages; page 1 completed Detect + Recognize; Inpaint on page 1 fails.
        for stage in [
            Stage::Detect,
            Stage::Recognize,
            Stage::Inpaint,
            Stage::Translate,
        ] {
            remove(&mut run, 0, stage);
        }
        remove(&mut run, 1, Stage::Detect);
        remove(&mut run, 1, Stage::Recognize);
        let inpaint_p1 = run
            .graph
            .node_indices()
            .find(|&n| run.graph[n].index == 1 && run.graph[n].stage == Stage::Inpaint)
            .expect("inpaint p1");

        let (mut scheduler, gpu, _) = test_scheduler(vec![run]);
        scheduler.fail(
            &Running {
                stage: Stage::Inpaint,
                jobs: vec![(
                    RunId(0),
                    inpaint_p1,
                    page_ids[1],
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(true)),
                    Arc::new(AtomicBool::new(false)),
                )],
                page: page_ids[1],
            },
            "inpaint failed: OOM",
        );
        assert!(scheduler.runs.is_empty());

        let retried = scheduler.retry_run(RunId(0))?.expect("continuation run");
        assert_ne!(retried, RunId(0));
        let mut nodes: Vec<(usize, Stage)> = scheduler.runs[0]
            .graph
            .node_weights()
            .map(|j| {
                (
                    page_ids.iter().position(|id| *id == j.page).unwrap(),
                    j.stage,
                )
            })
            .collect();
        nodes.sort();
        // Page 0 is completely excluded; Page 1 runs ONLY Inpaint+Translate (NOT Detect/Recognize);
        // Page 2 continues through all 4 stages.
        assert_eq!(
            nodes,
            vec![
                (1, Stage::Inpaint),
                (1, Stage::Translate),
                (2, Stage::Detect),
                (2, Stage::Recognize),
                (2, Stage::Inpaint),
                (2, Stage::Translate),
            ]
        );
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

        let (mut scheduler, gpu, events) = test_scheduler(vec![run]);

        // Model connection failed before any page started (`started == false`).
        scheduler.fail_translate(
            &Running {
                stage: Stage::Translate,
                jobs: vec![(
                    RunId(0),
                    t0,
                    page_ids[0],
                    Arc::new(MemberMetrics::default()),
                    Arc::new(AtomicBool::new(false)),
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

    fn make_test_run(
        run_id: RunId,
        pages: usize,
        stages: &[Stage],
    ) -> anyhow::Result<(tempfile::TempDir, Run)> {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(dir.path().join("project.khr"), Meta::default())?;
        let ops = (0..pages)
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
        let stages: BTreeSet<Stage> = stages.iter().copied().collect();
        let plan = Plan::new(&project, &Target::Project, &stages)?;
        let run = Run::new(
            run_id,
            Arc::new(Mutex::new(session)),
            project.id(),
            PipelineConfig::default(),
            plan,
        );
        Ok((dir, run))
    }

    #[tokio::test]
    async fn batch_admission_interleaves_projects_within_global_ahead_cap() -> anyhow::Result<()> {
        let (_dir_a, run_a) = make_test_run(RunId(0), 20, &[Stage::Detect])?;
        let (_dir_b, run_b) = make_test_run(RunId(1), 10, &[Stage::Detect])?;
        let project_a = run_a.project;
        let project_b = run_b.project;

        let (mut scheduler, gpu, _) = test_scheduler(vec![run_a, run_b]);

        // While Project A holds all AHEAD (3) slots, global cap prevents over-admission;
        // the instant one slot frees, Project B (with 0 in-flight) takes it ahead of A.
        let slot_a1 = scheduler.in_flight.acquire_batch(project_a, Stage::Detect);
        let slot_a2 = scheduler.in_flight.acquire_batch(project_a, Stage::Detect);
        let slot_a3 = scheduler.in_flight.acquire_batch(project_a, Stage::Detect);
        let ready = scheduler.ready();
        assert!(scheduler.next_batch_candidate(&ready).is_none());
        drop(slot_a3);
        let picked = scheduler
            .next_batch_candidate(&ready)
            .expect("project B must take the freed slot immediately");
        assert_eq!(scheduler.runs[picked.run].project, project_b);

        // From idle, both projects alternate fairly up to the global AHEAD (3) cap.
        drop((slot_a1, slot_a2));
        let mut slots = Vec::new();
        let mut admitted_projects = Vec::new();
        for _ in 0..AHEAD {
            let ready = scheduler.ready();
            let candidate = scheduler
                .next_batch_candidate(&ready)
                .expect("slot available");
            let project = scheduler.runs[candidate.run].project;
            scheduler.runs[candidate.run].graph[candidate.job].running = true;
            scheduler.admit_seq += 1;
            scheduler.last_admitted.insert(project, scheduler.admit_seq);
            slots.push(scheduler.in_flight.acquire_batch(project, candidate.stage));
            admitted_projects.push(project);
        }
        assert_eq!(admitted_projects, vec![project_a, project_b, project_a]);
        // Global AHEAD cap is reached, so no 4th local task admits until one finishes.
        let ready = scheduler.ready();
        assert!(scheduler.next_batch_candidate(&ready).is_none());

        drop(slots);
        gpu.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn many_open_projects_rotate_fairly_without_exceeding_ahead_cap() -> anyhow::Result<()> {
        let mut dirs = Vec::new();
        let mut runs = Vec::new();
        let mut projects = Vec::new();
        for i in 0..6u64 {
            let (dir, run) = make_test_run(RunId(i), 3, &[Stage::Detect])?;
            projects.push(run.project);
            dirs.push(dir);
            runs.push(run);
        }
        let (mut scheduler, gpu, _) = test_scheduler(runs);
        let mut slots = Vec::new();
        let mut admitted = Vec::new();
        for _ in 0..AHEAD {
            let ready = scheduler.ready();
            let candidate = scheduler
                .next_batch_candidate(&ready)
                .expect("global AHEAD slot available");
            let project = scheduler.runs[candidate.run].project;
            scheduler.runs[candidate.run].graph[candidate.job].running = true;
            scheduler.admit_seq += 1;
            scheduler.last_admitted.insert(project, scheduler.admit_seq);
            slots.push(scheduler.in_flight.acquire_batch(project, candidate.stage));
            admitted.push(project);
        }
        // Global cap holds at AHEAD (3), never oversubscribing CPU/RAM across 6 projects.
        assert_eq!(admitted, projects[..AHEAD]);
        assert!(scheduler.next_batch_candidate(&scheduler.ready()).is_none());

        // As each slot finishes, the remaining projects (3, 4, 5) rotate in next.
        for expected in &projects[AHEAD..] {
            slots.remove(0);
            let ready = scheduler.ready();
            let candidate = scheduler
                .next_batch_candidate(&ready)
                .expect("next waiting project admits");
            let project = scheduler.runs[candidate.run].project;
            assert_eq!(project, *expected);
            scheduler.runs[candidate.run].graph[candidate.job].running = true;
            scheduler.admit_seq += 1;
            scheduler.last_admitted.insert(project, scheduler.admit_seq);
            slots.push(scheduler.in_flight.acquire_batch(project, candidate.stage));
        }
        drop(slots);
        drop(dirs);
        gpu.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn recognize_batching_never_mixes_pages_from_different_runs() -> anyhow::Result<()> {
        let (_dir_a, run_a) = make_test_run(RunId(0), 3, &[Stage::Recognize])?;
        let (_dir_b, run_b) = make_test_run(RunId(1), 3, &[Stage::Recognize])?;
        let (scheduler, gpu, _) = test_scheduler(vec![run_a, run_b]);

        let ready = scheduler.ready();
        let first = ready
            .iter()
            .copied()
            .find(|c| c.priority.run == RunId(0))
            .expect("run 0 candidate");
        let grouped = scheduler.group_candidates(first, &ready);
        assert_eq!(grouped.len(), 3);
        assert!(grouped.iter().all(|c| c.priority.run == RunId(0)));

        gpu.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn stop_saves_unfinished_steps_and_retry_resumes_only_remaining_work()
    -> anyhow::Result<()> {
        let (_dir, mut run) = make_test_run(
            RunId(0),
            3,
            &[Stage::Detect, Stage::Recognize, Stage::Translate],
        )?;
        // Mark page 0's Detect as already finished by removing it from the graph.
        let p0_detect = run
            .graph
            .node_indices()
            .find(|&n| run.graph[n].index == 0 && run.graph[n].stage == Stage::Detect)
            .expect("page 0 detect");
        let p0_id = run.graph[p0_detect].page;
        run.graph.remove_node(p0_detect);

        let (mut scheduler, gpu, _) = test_scheduler(vec![run]);
        let stopped_run = scheduler.runs.remove(0);
        scheduler.stop_and_save_run(stopped_run);

        let record = scheduler
            .retryable
            .get(&RunId(0))
            .expect("stopped run must be saved in retryable");
        // 3 pages * 3 stages = 9 total minus 1 completed (p0 Detect) = 8 remaining.
        assert_eq!(record.jobs.len(), 8);
        assert!(
            !record
                .jobs
                .iter()
                .any(|j| j.page == p0_id && j.stage == Stage::Detect),
            "completed step must not be re-queued on resume"
        );

        let resumed_id = scheduler
            .retry_run(RunId(0))?
            .expect("resuming stopped run must spawn a resumed run");
        assert_ne!(resumed_id, RunId(0));
        assert_eq!(scheduler.runs.len(), 1);
        assert_eq!(scheduler.runs[0].id, resumed_id);
        assert_eq!(scheduler.runs[0].graph.node_count(), 8);
        assert!(
            !scheduler.runs[0]
                .graph
                .node_weights()
                .any(|j| j.page == p0_id && j.stage == Stage::Detect)
        );

        gpu.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn parallel_stages_stacks_with_koharu_defaults_and_presets() -> anyhow::Result<()> {
        let (_dir, mut run) = make_test_run(
            RunId(0),
            4,
            &[
                Stage::Detect,
                Stage::Recognize,
                Stage::Inpaint,
                Stage::Translate,
            ],
        )?;
        // Complete Detect on pages 0..3 so Recognize and Inpaint are ready alongside page 3's Detect.
        for i in 0..3 {
            let idx = run
                .graph
                .node_indices()
                .find(|&n| run.graph[n].index == i && run.graph[n].stage == Stage::Detect)
                .expect("detect node");
            run.graph.remove_node(idx);
        }
        // Also complete Recognize on pages 0..2 so Translate(0) and Translate(1) are both unlocked
        // once Translate(0) is running.
        for i in 0..2 {
            let idx = run
                .graph
                .node_indices()
                .find(|&n| run.graph[n].index == i && run.graph[n].stage == Stage::Recognize)
                .expect("recognize node");
            run.graph.remove_node(idx);
        }
        let cfg = Arc::make_mut(&mut run.config);
        cfg.translator.model = "openai/gpt-5-mini".to_owned();
        cfg.translator.use_batch_api = false;
        cfg.translator.batching = Batching::Single;

        let (mut scheduler, gpu, _) = test_scheduler(vec![run]);
        let project = scheduler.runs[0].project;

        // With parallel_stages = false (upstream Koharu Defaults): global batch cap is AHEAD (3).
        assert!(!scheduler.parallel_stages());
        let s1 = scheduler.in_flight.acquire_batch(project, Stage::Detect);
        let s2 = scheduler.in_flight.acquire_batch(project, Stage::Detect);
        let s3 = scheduler.in_flight.acquire_batch(project, Stage::Detect);
        assert!(
            scheduler.next_batch_candidate(&scheduler.ready()).is_none(),
            "upstream defaults must cap total in-flight local tasks at AHEAD (3)"
        );

        // Mark Translate(0) as running: with parallel_stages = false, Translate(1) must wait.
        let t0 = scheduler.runs[0]
            .graph
            .node_indices()
            .find(|&n| {
                scheduler.runs[0].graph[n].index == 0
                    && scheduler.runs[0].graph[n].stage == Stage::Translate
            })
            .expect("translate 0");
        scheduler.runs[0].graph[t0].running = true;
        assert!(
            !scheduler
                .ready()
                .iter()
                .any(|c| c.stage == Stage::Translate),
            "sequential mode must keep Translate(1) waiting while Translate(0) runs"
        );

        // Turn parallel_stages = true while keeping Koharu Defaults (max_in_flight_pages = None):
        // Now Recognize/Inpaint have their own lanes AND hosted Translate(1) unlocks!
        scheduler.hardware.write().parallel_stages = true;
        assert!(scheduler.parallel_stages());
        let ready = scheduler.ready();
        assert!(
            ready.iter().any(|c| c.stage == Stage::Translate),
            "parallel mode must unlock next hosted Translate chunk while Translate(0) runs"
        );
        let picked = scheduler
            .next_batch_candidate(&ready)
            .expect("parallel mode must admit a different stage lane alongside 3 Detect slots");
        assert_ne!(picked.stage, Stage::Detect);

        // Once Recognize and Inpaint each hold one lane alongside the 3 Detect
        // slots, total in-flight is capped at `AHEAD + 2` (5) so parallel_stages
        // never over-buffers decoded pages behind the single vision GPU thread.
        let s4 = scheduler.in_flight.acquire_batch(project, Stage::Recognize);
        let s5 = scheduler.in_flight.acquire_batch(project, Stage::Inpaint);
        assert!(
            scheduler.next_batch_candidate(&ready).is_none(),
            "parallel mode must cap local GPU lanes at AHEAD + 2 without duplicate stage pileup"
        );

        drop((s1, s2, s3, s4, s5));
        gpu.shutdown();
        Ok(())
    }
}

use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use koharu_runtime::HardwareConfig;
use koharu_scene::{ProjectId, Session};
use parking_lot::{Mutex, RwLock};
use tokio::sync::{broadcast, mpsc, oneshot};

use crate::{
    Error, Event, LoadedModel, PipelineConfig, Request, ResourceSample, Result, RunId,
    event::{Events, ResourceSampler, now_ms},
    gpu::Gpu,
    scheduler::{ActiveSteps, Command, Plan, Run, Scheduler},
};

/// Runs Koharu's models for the app, its canvas, and the agent alike: a
/// cheap handle to clone. The scheduler and the thread owning the models end
/// when the last handle drops.
#[derive(Clone)]
pub struct Pipeline(Arc<Shared>);

struct Shared {
    config: Arc<RwLock<PipelineConfig>>,
    hardware: Arc<RwLock<HardwareConfig>>,
    events: Events,
    commands: mpsc::UnboundedSender<Command>,
    gpu: Gpu,
    loaded: Arc<RwLock<Vec<LoadedModel>>>,
    active_steps: ActiveSteps,
    next: Arc<AtomicU64>,
}

impl Pipeline {
    /// Starts the scheduler and the thread owning the models, so it needs a
    /// Tokio runtime. Models load on first use.
    #[must_use]
    pub fn new(config: PipelineConfig) -> Self {
        Self::with_sampler(config, Arc::new(ResourceSample::default))
    }

    /// Starts the pipeline with a resource sampler called when stages, batches,
    /// and runs finish to attach CPU/RAM/VRAM telemetry.
    #[must_use]
    pub fn with_sampler(config: PipelineConfig, sampler: ResourceSampler) -> Self {
        let config = Arc::new(RwLock::new(config));
        let hardware = Arc::new(RwLock::new(koharu_runtime::hardware_config()));
        let events = Events::new(sampler);
        let loaded = Arc::new(RwLock::new(Vec::new()));
        let active_steps: ActiveSteps = Arc::default();
        let next = Arc::new(AtomicU64::new(0));
        let (commands, gpu) = Scheduler::spawn(
            Arc::clone(&config),
            Arc::clone(&hardware),
            events.clone(),
            Arc::clone(&loaded),
            Arc::clone(&next),
            Arc::clone(&active_steps),
        );
        Self(Arc::new(Shared {
            config,
            hardware,
            events,
            commands,
            gpu,
            loaded,
            active_steps,
            next,
        }))
    }

    /// Snapshot of all ML models currently resident on the pipeline GPU thread.
    #[must_use]
    pub fn loaded_models(&self) -> Vec<LoadedModel> {
        self.0.loaded.read().clone()
    }

    /// Follows a changed `[pipeline]`. A model switched away from leaves
    /// memory once the work queued with it ends; runs already asked for keep
    /// the settings they started with.
    pub fn set_config(&self, config: PipelineConfig) {
        *self.0.config.write() = config;
        self.send(Command::Settle);
    }

    /// Follows a changed `[hardware]`, applying live thread-count, cache-flush,
    /// in-flight page cap, and model keep-alive updates immediately.
    pub fn set_hardware_config(&self, mut config: HardwareConfig) {
        config.sanitize();
        *self.0.hardware.write() = config;
        self.send(Command::HardwareChanged);
    }

    /// What every run tells the app from now on.
    #[must_use]
    pub fn events(&self) -> broadcast::Receiver<Event> {
        self.0.events.subscribe()
    }

    /// Queues `request` on the project `session` holds and returns its run.
    pub fn run(&self, session: Arc<Mutex<Session>>, request: Request) -> Result<RunId> {
        let config = request
            .config
            .unwrap_or_else(|| self.0.config.read().clone());
        let (project, detected_empty) = {
            let guard = session.lock();
            (guard.project(), guard.detected_empty().clone())
        };
        let project_id = project.id();
        let active_steps: HashSet<_> = if request.skip_completed {
            self.0
                .active_steps
                .lock()
                .get(&project_id)
                .map(|steps| steps.keys().copied().collect())
                .unwrap_or_default()
        } else {
            HashSet::new()
        };
        let plan = Plan::for_run(
            &project,
            &request.target,
            &request.stages,
            &config,
            request.skip_completed,
            &detected_empty,
            &active_steps,
        )?;
        let id = RunId(self.0.next.fetch_add(1, Ordering::Relaxed));
        // Register project ownership before emitting `Event::Queued` so
        // listeners can route every event of the run to the right window.
        self.0.events.register_project(id, project_id);
        let full_steps = plan.full_page_steps();
        if !full_steps.is_empty() {
            let mut active = self.0.active_steps.lock();
            let entry = active.entry(project_id).or_default();
            for step in full_steps {
                *entry.entry(step).or_insert(0) += 1;
            }
        }
        let pages = plan.page_ids();
        let stages = plan.stages();
        let stage_steps = plan.stage_steps();
        let page_stages = plan.page_stages();
        let steps = plan.steps();
        self.0.events.send(Event::Queued {
            run: id,
            steps,
            pages,
            stages,
            stage_steps,
            page_stages,
            started_at_ms: now_ms(),
        });
        let run = Run::new(id, session, project_id, config, plan);
        self.send(Command::Run(run));
        Ok(id)
    }

    /// Retries a run's failed/halted stage(s) in-place if the run is still
    /// active (returning the same `RunId`), or starts a continuation run with
    /// strictly the failed and unfinished steps if the run has ended (returning
    /// the new `RunId`). Returns `None` when nothing remains to retry.
    pub async fn retry(&self, run: RunId) -> Result<Option<RunId>> {
        let (reply, receiver) = oneshot::channel();
        self.send(Command::Retry { run, reply });
        receiver
            .await
            .map_err(|_| Error::invalid("the pipeline scheduler is no longer running"))?
    }

    /// What `run` told so far, its events in order, once it ended or `wait`
    /// is over, whichever comes first; its last event says how it ended, as
    /// ComfyUI's `/history/{prompt_id}` keeps a prompt's.
    pub async fn history(&self, run: RunId, wait: Duration) -> Result<Vec<Event>> {
        self.0
            .events
            .history(run, wait)
            .await
            .ok_or_else(|| Error::invalid(format!("there is no run {}", run.0)))
    }

    /// What every run told so far, run by run, for a listener that came
    /// late, such as an interface that reloaded.
    #[must_use]
    pub fn told(&self) -> Vec<Event> {
        self.0.events.told()
    }

    /// What runs on `project` started at or after `since` told so far.
    #[must_use]
    pub fn told_for(&self, project: ProjectId, since: RunId) -> Vec<Event> {
        self.0.events.told_for(project, since)
    }

    /// The `RunId` that will be assigned to the next queued run.
    #[must_use]
    pub fn next_run_id(&self) -> RunId {
        RunId(self.0.next.load(Ordering::Relaxed))
    }

    /// The project that owns `run`, if known.
    #[must_use]
    pub fn run_project(&self, run: RunId) -> Option<ProjectId> {
        self.0.events.project_of(run)
    }

    /// Stops every run and synchronously unloads and joins the GPU thread so
    /// native ML allocators (MPS/CUDA/llama.cpp) tear down before process exit.
    pub fn shutdown(&self) {
        self.stop();
        self.0.gpu.shutdown();
    }

    /// Stops every run, running and queued. What they finished stays, and
    /// nothing more is written; a model call on the GPU finishes, but a
    /// local translation stops at its next token.
    pub fn stop(&self) {
        self.send(Command::Stop(None));
    }

    /// Stops a single run, running or queued, leaving other runs untouched.
    pub fn stop_run(&self, run: RunId) {
        self.send(Command::Stop(Some(run)));
    }

    /// Stops every run belonging to `project`, leaving other open projects'
    /// runs untouched.
    pub fn stop_project(&self, project: ProjectId) {
        self.send(Command::StopProject(project));
    }

    /// Unloads every model once the GPU's current work ends, as ComfyUI's
    /// Unload Models does.
    pub fn unload(&self) {
        self.send(Command::Unload);
    }

    /// Forgets the translation conversation of a project that closed.
    pub fn close(&self, project: ProjectId) {
        self.send(Command::Close(project));
    }

    /// Tells the scheduler `command`, unless the runtime shutting down as
    /// Koharu quits ended it, which leaves nothing to tell; a panic closes
    /// Koharu, so nothing else ends it first.
    fn send(&self, command: Command) {
        let _ = self.0.commands.send(command);
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, time::Instant};

    use koharu_scene::Edit;
    use serde_json::json;

    use super::*;
    use crate::{Event, Outcome, Stage, Target};

    /// A project of one blank page, with no scan, so detection loads no
    /// model, in a folder removed with it.
    fn project() -> anyhow::Result<(tempfile::TempDir, Arc<Mutex<Session>>)> {
        let dir = tempfile::tempdir()?;
        let mut session =
            Session::create(dir.path().join("test.khr"), koharu_scene::Meta::default())?;
        session.apply(Edit {
            label: "test".to_owned(),
            ops: vec![serde_json::from_value(json!({
                "op": "add_page", "index": 0, "size": {"width": 100, "height": 100},
            }))?],
        })?;
        Ok((dir, Arc::new(Mutex::new(session))))
    }

    #[tokio::test]
    async fn a_run_keeps_its_history_after_it_ended() {
        let (_dir, session) = project().expect("a project");
        let pipeline = Pipeline::new(PipelineConfig::default());
        let request = Request {
            target: Target::Project,
            stages: BTreeSet::from([Stage::Detect]),
            config: None,
            skip_completed: false,
        };
        let run = pipeline.run(session, request).expect("the run starts");
        for _ in 0..2 {
            let history = pipeline
                .history(run, Duration::from_secs(5))
                .await
                .expect("a history");
            assert!(matches!(
                history.last(),
                Some(Event::Ended {
                    run: ended_run,
                    outcome: Outcome::Done,
                    ..
                }) if *ended_run == run
            ));
        }
    }

    #[tokio::test]
    async fn an_unknown_run_fails_at_once() {
        let pipeline = Pipeline::new(PipelineConfig::default());
        let asked = Instant::now();
        let error = pipeline
            .history(RunId(999), Duration::from_secs(30))
            .await
            .expect_err("no such run");
        assert!(error.to_string().contains("999"), "{error}");
        assert!(asked.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn stop_run_leaves_other_runs_running() {
        let (_dir_a, session_a) = project().expect("project a");
        let (_dir_b, session_b) = project().expect("project b");
        let pipeline = Pipeline::new(PipelineConfig::default());
        let req = || Request {
            target: Target::Project,
            stages: BTreeSet::from([Stage::Detect]),
            config: None,
            skip_completed: false,
        };
        let run_a = pipeline.run(session_a, req()).expect("run a");
        let run_b = pipeline.run(session_b, req()).expect("run b");
        pipeline.stop_run(run_a);
        let history_a = pipeline
            .history(run_a, Duration::from_secs(5))
            .await
            .expect("history a");
        let history_b = pipeline
            .history(run_b, Duration::from_secs(5))
            .await
            .expect("history b");
        assert!(matches!(
            history_a.last(),
            Some(Event::Ended {
                run,
                outcome: Outcome::Stopped | Outcome::Done,
                ..
            }) if *run == run_a
        ));
        assert!(matches!(
            history_b.last(),
            Some(Event::Ended {
                run,
                outcome: Outcome::Done,
                ..
            }) if *run == run_b
        ));
    }

    #[tokio::test]
    async fn told_for_isolates_runs_by_project_and_open_session() {
        let (_dir_a, session_a) = project().expect("project a");
        let (_dir_b, session_b) = project().expect("project b");
        let id_a = session_a.lock().id();
        let id_b = session_b.lock().id();
        let pipeline = Pipeline::new(PipelineConfig::default());
        let req = || Request {
            target: Target::Project,
            stages: BTreeSet::from([Stage::Detect]),
            config: None,
            skip_completed: false,
        };

        let first_a = pipeline.run(Arc::clone(&session_a), req()).expect("run a1");
        let _ = pipeline.history(first_a, Duration::from_secs(5)).await;
        assert_eq!(pipeline.run_project(first_a), Some(id_a));

        // Opening project B after project A's run must see none of A's events.
        let b_since = pipeline.next_run_id();
        assert!(pipeline.told_for(id_b, b_since).is_empty());

        // Reopening project A later must not resurface runs from before it reopened.
        let a_reopened = pipeline.next_run_id();
        assert!(pipeline.told_for(id_a, a_reopened).is_empty());

        let run_b = pipeline.run(session_b, req()).expect("run b");
        let _ = pipeline.history(run_b, Duration::from_secs(5)).await;
        assert_eq!(pipeline.run_project(run_b), Some(id_b));
        let events_b = pipeline.told_for(id_b, b_since);
        assert!(!events_b.is_empty());
        assert!(events_b.iter().all(|event| match event {
            Event::Queued { run, .. }
            | Event::BatchStarted { run, .. }
            | Event::BatchFinished { run, .. }
            | Event::Started { run, .. }
            | Event::Finished { run, .. }
            | Event::Failed { run, .. }
            | Event::StageFailed { run, .. }
            | Event::StageRetrying { run, .. }
            | Event::StageRetried { run, .. }
            | Event::Ended { run, .. } => *run == run_b,
        }));
        assert!(matches!(
            events_b.last(),
            Some(Event::Ended { run, .. }) if *run == run_b
        ));
        assert!(pipeline.told_for(id_a, a_reopened).is_empty());

        pipeline.shutdown();
    }

    #[tokio::test]
    async fn translation_error_does_not_stop_other_stages_in_run() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut session =
            Session::create(dir.path().join("multi.khr"), koharu_scene::Meta::default())
                .expect("session");
        session
            .apply(Edit {
                label: "setup".to_owned(),
                ops: serde_json::from_value(json!([
                    {"op": "add_page", "id": "$p0", "index": 0, "size": {"width": 100, "height": 100}},
                    {"op": "add_layer", "page": "$p0", "index": 0, "layer": {
                        "kind": "block", "source": {"content": "猫", "language": "ja"}
                    }},
                    {"op": "add_page", "id": "$p1", "index": 1, "size": {"width": 100, "height": 100}},
                    {"op": "add_layer", "page": "$p1", "index": 0, "layer": {
                        "kind": "block", "source": {"content": "犬", "language": "ja"}
                    }},
                    {"op": "add_page", "id": "$p2", "index": 2, "size": {"width": 100, "height": 100}},
                    {"op": "add_layer", "page": "$p2", "index": 0, "layer": {
                        "kind": "block", "source": {"content": "鳥", "language": "ja"}
                    }},
                ]))
                .expect("ops"),
            })
            .expect("apply");
        let session = Arc::new(Mutex::new(session));
        let mut config = PipelineConfig::default();
        config.translator.model = "nonexistent/model".to_owned();
        let pipeline = Pipeline::new(config);
        let run = pipeline
            .run(
                session,
                Request {
                    target: Target::Project,
                    stages: BTreeSet::from([
                        Stage::Detect,
                        Stage::Recognize,
                        Stage::Inpaint,
                        Stage::Translate,
                    ]),
                    config: None,
                    skip_completed: false,
                },
            )
            .expect("run");

        let history = pipeline
            .history(run, Duration::from_secs(5))
            .await
            .expect("history");

        // All 3 pages must finish Detect, Recognize, and Inpaint despite Translate failing.
        for expected_stage in [Stage::Detect, Stage::Recognize, Stage::Inpaint] {
            let finished = history
                .iter()
                .filter(|event| {
                    matches!(event, Event::Finished { stage, .. } if *stage == expected_stage)
                })
                .count();
            assert_eq!(
                finished, 3,
                "expected all 3 pages to finish {expected_stage}, got {finished}"
            );
        }
        assert!(matches!(
            history.last(),
            Some(Event::Ended {
                outcome: Outcome::Failed {
                    stage: Stage::Translate,
                    ..
                },
                ..
            })
        ));

        // Retrying the failed run must queue ONLY Translate across the 3 pages
        // and must NOT restart Detect, Recognize, or Inpaint.
        let retry_run = pipeline
            .retry(run)
            .await
            .expect("retry")
            .expect("continuation run id");
        assert_ne!(retry_run, run);
        let retry_history = pipeline
            .history(retry_run, Duration::from_secs(5))
            .await
            .expect("retry history");
        assert!(matches!(
            retry_history.first(),
            Some(Event::Queued { stages, steps: 3, .. }) if stages == &[Stage::Translate]
        ));
        pipeline.shutdown();
    }
}

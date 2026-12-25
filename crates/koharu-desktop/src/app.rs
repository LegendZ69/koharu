//! The app's state: the projects folder, each open window's workspace (its
//! own project, canvas, undo history, and agent), the shared renderer, and the
//! shared pipeline. Each project may be open in at most one window at a time;
//! opening it from another window focuses the window that holds it.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use anyhow::{Context as _, Result};
use futures::StreamExt as _;
use koharu_agent::{Agent, McpServer, Tools};
use koharu_canvas::{Canvas, Effect, Facing, Side, Snapshot};
use koharu_pipeline::{
    Area, Event as PipelineEvent, Pipeline, PipelineConfig, Request, RunId, Stage, Target,
};
use koharu_renderer::{Gpu, Renderer};
use koharu_scene::{Change, EXTENSION, Edit, PageId, ProjectId, Session};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager as _};
use tauri_runtime_cef::CefRuntime;
use tokio::sync::{
    Notify,
    broadcast::{
        Receiver,
        error::{RecvError, TryRecvError},
    },
    oneshot,
};
use tokio_util::task::AbortOnDropHandle;

use crate::{
    commands::{agent, import},
    events::{self, Event},
    extension_checker,
    library::Library,
    resources::{Collector, LoadedModelInfo, ResourceMonitor, SystemResources},
    screen::{self, Screen},
};

/// One editor window's independent workspace: its native screen and open project.
pub struct Workspace {
    pub label: String,
    pub screen: Screen,
    pub project: Mutex<Option<Project>>,
}

impl Workspace {
    fn new(label: impl Into<String>) -> Self {
        let label = label.into();
        Self {
            screen: Screen::new(label.clone()),
            label,
            project: Mutex::new(None),
        }
    }
}

pub struct App {
    pub library: Library,
    pub renderer: Renderer,
    pub pipeline: Pipeline,
    pub resources: Arc<ResourceMonitor>,
    workspaces: Mutex<HashMap<String, Arc<Workspace>>>,
    /// Label of the most recently focused editor window.
    focused: Mutex<String>,
    /// Labels of windows currently hidden/occluded (`WindowEvent::Occluded(true)`).
    occluded_windows: Mutex<HashSet<String>>,
    /// Number of currently active pipeline runs across all windows.
    active_runs: Arc<AtomicUsize>,
    /// Counter for secondary window labels (`workspace-1`, `workspace-2`, ...).
    next_window: AtomicU64,
    /// Held while it opens what the system asked, one request at a time.
    opening: Mutex<()>,
    /// Set once the app starts, before anything is told.
    handle: OnceLock<AppHandle<CefRuntime>>,
    /// Shared GPU handle and whether CEF uses shared textures, for new windows.
    graphics: OnceLock<(Arc<Gpu>, bool)>,
    /// Set once it listens; serves the focused window's open project.
    mcp: OnceLock<McpServer>,
    /// Kept from first use, as X11 serves copied text from the handle that
    /// copied it, and that text goes with the handle unless a clipboard
    /// manager takes it.
    clipboard: Mutex<Option<arboard::Clipboard>>,
    /// Signals that the projects folder or open-project metadata changed.
    projects_dirty: Arc<Notify>,
    /// Wakes the background resource sampler on demand (e.g. when a run starts
    /// or the Resource Monitor popover opens).
    resources_wake: Arc<Notify>,
    /// Live OS watcher on `library.root()`, kept alive until shutdown.
    projects_watcher: Mutex<Option<notify::RecommendedWatcher>>,
    /// Signals that Better AnymeX's local extensions or configured repos changed.
    anymex_extensions_dirty: Arc<Notify>,
    /// Live OS watcher on Better AnymeX's local extensions folder.
    anymex_extensions_watcher: Mutex<Option<notify::RecommendedWatcher>>,
    /// Deferred Mangayomi/AnymeX deletion notifications, cancelled if undone.
    pending_delete_notifiers: Mutex<HashMap<String, tokio::task::AbortHandle>>,
}

/// The page facing the shown one in a two-page spread, and its side.
#[derive(Clone, Copy, Debug, Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct FacingPage {
    pub page: PageId,
    pub side: Side,
}

/// What the canvas shows of an open project: its session, its page, and
/// the page facing that one in a spread.
type Shown = (Arc<Mutex<Session>>, Option<PageId>, Option<FacingPage>);

/// The open project in a window, and what runs on it, which go when it closes.
pub struct Project {
    pub id: ProjectId,
    pub name: String,
    pub session: Arc<Mutex<Session>>,
    /// First `RunId` that can belong to this open session; older runs (even on
    /// the same project from before it was closed) are never routed here.
    since_run: RunId,
    /// The page the canvas shows; `None` when the project has none.
    pub page: Option<PageId>,
    /// Last settled page order, so removing the shown page steps to its
    /// neighbor instead of jumping back to the first page.
    pub(crate) page_order: Vec<PageId>,
    /// The page facing it, while the reader shows a two-page spread.
    pub facing: Option<FacingPage>,
    /// The conversation with the agent, on the model it was made with.
    pub conversation: Option<(String, Arc<tokio::sync::Mutex<Agent>>)>,
    /// The agent's run going on, numbered, which closing aborts.
    pub run: Option<(u64, AbortOnDropHandle<()>)>,
    /// An extension's chapter loading into it, which closing stops.
    pub loading: Option<AbortOnDropHandle<()>>,
    /// Shows and tells the session's changes.
    _relay: AbortOnDropHandle<()>,
}

impl App {
    pub fn new(
        library: Library,
        renderer: Renderer,
        pipeline: Pipeline,
        resources: Arc<ResourceMonitor>,
    ) -> Self {
        let mut workspaces = HashMap::new();
        workspaces.insert(
            screen::MAIN.to_owned(),
            Arc::new(Workspace::new(screen::MAIN)),
        );
        Self {
            library,
            renderer,
            pipeline,
            resources,
            workspaces: Mutex::new(workspaces),
            focused: Mutex::new(screen::MAIN.to_owned()),
            occluded_windows: Mutex::new(HashSet::new()),
            active_runs: Arc::new(AtomicUsize::new(0)),
            next_window: AtomicU64::new(1),
            opening: Mutex::new(()),
            handle: OnceLock::new(),
            graphics: OnceLock::new(),
            mcp: OnceLock::new(),
            clipboard: Mutex::new(None),
            projects_dirty: Arc::new(Notify::new()),
            resources_wake: Arc::new(Notify::new()),
            projects_watcher: Mutex::new(None),
            anymex_extensions_dirty: Arc::new(Notify::new()),
            anymex_extensions_watcher: Mutex::new(None),
            pending_delete_notifiers: Mutex::new(HashMap::new()),
        }
    }

    pub fn set_graphics(&self, gpu: Arc<Gpu>, shared: bool) {
        let _ = self.graphics.set((gpu, shared));
    }

    /// Returns the workspace for `label`, inserting a detached one if none
    /// exists yet (e.g., before a window opens or in tests).
    pub fn workspace(&self, label: &str) -> Arc<Workspace> {
        let mut workspaces = self.workspaces.lock();
        Arc::clone(
            workspaces
                .entry(label.to_owned())
                .or_insert_with(|| Arc::new(Workspace::new(label))),
        )
    }

    /// Screen for window `label`.
    pub fn screen(&self, label: &str) -> Screen {
        self.workspace(label).screen.clone()
    }

    /// The most recently focused live editor window label, if any.
    pub fn active_label(&self) -> String {
        let workspaces = self.workspaces.lock();
        let focused = self.focused.lock().clone();
        if workspaces.contains_key(&focused) {
            return focused;
        }
        if workspaces.contains_key(screen::MAIN) {
            return screen::MAIN.to_owned();
        }
        workspaces
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| screen::MAIN.to_owned())
    }

    /// Uses the clipboard, made on first use.
    fn clipboard<T>(
        &self,
        f: impl FnOnce(&mut arboard::Clipboard) -> Result<T, arboard::Error>,
    ) -> Result<T, arboard::Error> {
        let mut clipboard = self.clipboard.lock();
        let clipboard = match &mut *clipboard {
            Some(clipboard) => clipboard,
            none => none.insert(arboard::Clipboard::new()?),
        };
        f(clipboard)
    }

    /// Lets the clipboard go as Koharu quits.
    pub fn let_go_of_clipboard(&self) {
        self.clipboard.lock().take();
    }

    /// Releases native resources and stops/joins ML worker threads before
    /// process exit tears down C++ static allocators (libtorch MPS / llama.cpp).
    pub fn shutdown(&self) {
        self.projects_watcher.lock().take();
        self.anymex_extensions_watcher.lock().take();
        self.cancel_all_delete_notifies();
        for purged in self.library.take_all_unnotified() {
            crate::commands::project::notify_running_external_deleted(
                &purged.name,
                Some(&purged.original_path),
            );
        }
        self.let_go_of_clipboard();
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        for ws in workspaces {
            if let Some(project) = ws.project.lock().take() {
                if let Some(page) = project.page {
                    let path = project.session.lock().path().to_path_buf();
                    self.library.save_last_page(&path, page);
                }
                drop(project);
            }
        }
        self.pipeline.shutdown();
    }

    /// Current system resource snapshot (CPU, RAM, GPU/VRAM, loaded models).
    /// Wakes the background sampler when the cached reading is stale so opening
    /// the Resource Monitor gets fresh metrics promptly without polling rapidly
    /// while idle.
    pub fn system_resources(&self) -> SystemResources {
        let mut snapshot = self.resources.snapshot();
        snapshot.loaded_models = self.loaded_models();
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        if now_ms.saturating_sub(snapshot.updated_at_ms) >= 1_500 {
            self.resources_wake.notify_one();
        }
        snapshot
    }

    fn loaded_models(&self) -> Vec<LoadedModelInfo> {
        let mut models: Vec<LoadedModelInfo> = self
            .pipeline
            .loaded_models()
            .into_iter()
            .map(|model| LoadedModelInfo {
                stage: model.stage.to_string(),
                name: model.name,
                device: model.device,
            })
            .collect();
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        for ws in workspaces {
            if let Some(project) = ws.project.lock().as_ref()
                && let Some((model, _)) = &project.conversation
                && model.starts_with("koharu/")
                && !models.iter().any(|m| m.stage == "agent" && m.name == *model)
            {
                models.push(LoadedModelInfo {
                    stage: "agent".to_owned(),
                    name: model.clone(),
                    device: "Local LLM".to_owned(),
                });
            }
        }
        models
    }

    /// Starts forwarding pipeline events (per-window), downloads (global),
    /// system resource telemetry, the runtime, and serving MCP.
    pub fn start(self: &Arc<Self>, handle: AppHandle<CefRuntime>) {
        let _ = self.handle.set(handle);
        let app = Arc::clone(self);
        let mut runs = self.pipeline.events();
        let active_runs = Arc::clone(&self.active_runs);
        let active_runs_poll = Arc::clone(&self.active_runs);
        tauri::async_runtime::spawn(async move {
            loop {
                match runs.recv().await {
                    Ok(event) => {
                        match &event {
                            PipelineEvent::Queued { .. } => {
                                if active_runs.fetch_add(1, Ordering::Relaxed) == 0 {
                                    app.resources_wake.notify_one();
                                }
                            }
                            PipelineEvent::Ended { .. } => {
                                let prev = active_runs.fetch_update(
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                    |n| Some(n.saturating_sub(1)),
                                );
                                // Refresh visible start views once the last active
                                // pipeline finishes so progress counts settle promptly.
                                if matches!(prev, Ok(1)) && app.has_visible_start_view_window() {
                                    app.projects_dirty.notify_one();
                                }
                            }
                            _ => {}
                        }
                        let run = event_run(&event);
                        if let Some(label) = app.find_run_window(run) {
                            app.emit_to(&label, events::PIPELINE, event);
                        }
                    }
                    Err(RecvError::Lagged(_)) => {}
                    Err(RecvError::Closed) => return,
                }
            }
        });
        let app = Arc::clone(self);
        let resources_wake = Arc::clone(&self.resources_wake);
        tauri::async_runtime::spawn(async move {
            let collector = Arc::new(Mutex::new(Collector::new()));
            let mut last_emitted: Option<SystemResources> = None;
            let mut forced_refresh = true;
            loop {
                let busy = active_runs_poll.load(Ordering::Relaxed) > 0;
                let targets = app.visible_editor_windows();
                if forced_refresh || busy || !targets.is_empty() {
                    let models = app.loaded_models();
                    let col = Arc::clone(&collector);
                    if let Ok(snapshot) =
                        tokio::task::spawn_blocking(move || col.lock().collect(models)).await
                    {
                        app.resources.update(snapshot.clone());
                        let changed = last_emitted
                            .as_ref()
                            .is_none_or(|prev| !prev.visually_equal(&snapshot));
                        if !targets.is_empty() && (forced_refresh || changed) {
                            last_emitted = Some(snapshot.clone());
                            for label in targets {
                                app.emit_to(&label, events::RESOURCES, snapshot.clone());
                            }
                        }
                    }
                }
                let interval = if busy {
                    std::time::Duration::from_millis(3000)
                } else {
                    std::time::Duration::from_millis(15000)
                };
                forced_refresh = tokio::select! {
                    () = tokio::time::sleep(interval) => false,
                    () = resources_wake.notified() => true,
                };
            }
        });
        let app = Arc::clone(self);
        // Subscribed before the runtime starts, so its first download is told.
        let mut transfers = koharu_runtime::transfers();
        tauri::async_runtime::spawn(async move {
            while let Some(transfer) = transfers.next().await {
                app.emit(events::DOWNLOAD, transfer);
            }
        });
        // The runtime starts now rather than when a model first needs it, so
        // the interface can name the GPU from the start. A failed start is
        // tried again when a model or the interface next asks for the device.
        tauri::async_runtime::spawn(async {
            if let Err(error) = koharu_runtime::device().await {
                tracing::warn!("the runtime didn't start: {error:#}");
            }
        });
        let app = Arc::clone(self);
        let watch_app = Arc::clone(self);
        let dirty = Arc::clone(&self.projects_dirty);
        match self.library.watch(move || {
            if watch_app.has_visible_start_view_window() {
                dirty.notify_one();
            }
        }) {
            Ok(watcher) => {
                *self.projects_watcher.lock() = Some(watcher);
            }
            Err(error) => {
                tracing::warn!("couldn't watch projects folder: {error:#}");
            }
        }
        let dirty = Arc::clone(&self.projects_dirty);
        let active_runs_projects = Arc::clone(&self.active_runs);
        tauri::async_runtime::spawn(async move {
            const IDLE_DEBOUNCE: std::time::Duration = std::time::Duration::from_millis(250);
            const IDLE_MAX_WAIT: std::time::Duration = std::time::Duration::from_millis(1200);
            const BUSY_THROTTLE: std::time::Duration = std::time::Duration::from_secs(5);
            let mut last_emit = tokio::time::Instant::now()
                .checked_sub(BUSY_THROTTLE)
                .unwrap_or_else(tokio::time::Instant::now);
            loop {
                dirty.notified().await;
                let busy = active_runs_projects.load(Ordering::Relaxed) > 0;
                if busy {
                    let elapsed = last_emit.elapsed();
                    if elapsed < BUSY_THROTTLE {
                        tokio::time::sleep(BUSY_THROTTLE - elapsed).await;
                    }
                } else {
                    let deadline = tokio::time::Instant::now() + IDLE_MAX_WAIT;
                    loop {
                        let now = tokio::time::Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let wait = IDLE_DEBOUNCE.min(deadline - now);
                        match tokio::time::timeout(wait, dirty.notified()).await {
                            Ok(()) => continue,
                            Err(_) => break,
                        }
                    }
                }
                let start_views = app.visible_start_view_windows();
                if !start_views.is_empty() {
                    last_emit = tokio::time::Instant::now();
                    for label in start_views {
                        app.emit_to(&label, events::PROJECTS, ());
                    }
                }
            }
        });
        let ext_dirty = Arc::clone(&self.anymex_extensions_dirty);
        match extension_checker::watch_anymex_extensions(move || {
            ext_dirty.notify_one();
        }) {
            Ok(watcher) => {
                *self.anymex_extensions_watcher.lock() = watcher;
            }
            Err(error) => {
                tracing::warn!("couldn't watch Better AnymeX extensions folder: {error:#}");
            }
        }
        let app = Arc::clone(self);
        let ext_dirty = Arc::clone(&self.anymex_extensions_dirty);
        tauri::async_runtime::spawn(async move {
            const DEBOUNCE: std::time::Duration = std::time::Duration::from_millis(800);
            const MAX_WAIT: std::time::Duration = std::time::Duration::from_millis(2500);
            loop {
                ext_dirty.notified().await;
                let deadline = tokio::time::Instant::now() + MAX_WAIT;
                loop {
                    let now = tokio::time::Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let wait = DEBOUNCE.min(deadline - now);
                    match tokio::time::timeout(wait, ext_dirty.notified()).await {
                        Ok(()) => continue,
                        Err(_) => break,
                    }
                }
                app.emit(events::ANYMEX_EXTENSIONS, ());
            }
        });
        let app = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            match McpServer::start(7878, agent::toolset()).await {
                Ok(server) => {
                    let _ = app.mcp.set(server);
                    app.sync_mcp();
                }
                Err(error) => {
                    tracing::warn!("couldn't serve MCP on port 7878: {error:#}");
                }
            }
        });
    }

    fn sync_mcp(&self) {
        let Some(server) = self.mcp.get() else {
            return;
        };
        let ws = self.workspace(&self.active_label());
        let project = ws.project.lock();
        server.open(project.as_ref().map(|project| self.tools(project)));
    }

    /// Signals that the managed projects list should refresh in open start views.
    pub fn notify_projects_changed(&self) {
        self.projects_dirty.notify_one();
    }

    /// Schedules deferred deletion notifications to running Mangayomi and AnymeX
    /// instances after the immediate undo window elapses.
    pub fn schedule_delete_notify(self: &Arc<Self>, id: String) {
        const GRACE: std::time::Duration = std::time::Duration::from_secs(12);
        let app = Arc::clone(self);
        let task_id = id.clone();
        let handle = tokio::spawn(async move {
            tokio::time::sleep(GRACE).await;
            app.pending_delete_notifiers.lock().remove(&task_id);
            if let Some((name, path)) = app.library.take_external_notify(&task_id) {
                let _ = tokio::task::spawn_blocking(move || {
                    crate::commands::project::notify_running_external_deleted(&name, Some(&path));
                })
                .await;
            }
        });
        if let Some(previous) = self
            .pending_delete_notifiers
            .lock()
            .insert(id, handle.abort_handle())
        {
            previous.abort();
        }
    }

    /// Cancels any pending external deletion notification for trashed project `id`.
    pub fn cancel_delete_notify(&self, id: &str) {
        if let Some(handle) = self.pending_delete_notifiers.lock().remove(id) {
            handle.abort();
        }
    }

    /// Cancels all pending external deletion notifications.
    pub fn cancel_all_delete_notifies(&self) {
        for (_, handle) in self.pending_delete_notifiers.lock().drain() {
            handle.abort();
        }
    }

    /// Visible (non-occluded) windows currently showing the start screen.
    pub fn visible_start_view_windows(&self) -> Vec<String> {
        let occluded = self.occluded_windows.lock().clone();
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        workspaces
            .into_iter()
            .filter(|ws| !occluded.contains(&ws.label) && ws.project.lock().is_none())
            .map(|ws| ws.label.clone())
            .collect()
    }

    /// Whether any visible (non-occluded) window is showing the start screen.
    pub fn has_visible_start_view_window(&self) -> bool {
        !self.visible_start_view_windows().is_empty()
    }

    /// Visible (non-occluded) windows currently holding an open project (where
    /// the Editor's ResourceMonitor is mounted).
    pub fn visible_editor_windows(&self) -> Vec<String> {
        let occluded = self.occluded_windows.lock().clone();
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        workspaces
            .into_iter()
            .filter(|ws| !occluded.contains(&ws.label) && ws.project.lock().is_some())
            .map(|ws| ws.label.clone())
            .collect()
    }

    /// Tracks OS window occlusion (`WindowEvent::Occluded`) so background/hidden
    /// windows skip redundant resource and project-list broadcasts, and refreshes
    /// them once revealed.
    pub fn window_occluded(&self, label: &str, occluded: bool) {
        let changed = {
            let mut set = self.occluded_windows.lock();
            if occluded {
                set.insert(label.to_owned())
            } else {
                set.remove(label)
            }
        };
        if !occluded && changed {
            let on_start_view = self
                .workspaces
                .lock()
                .get(label)
                .cloned()
                .map(|ws| ws.project.lock().is_none());
            match on_start_view {
                Some(true) => self.emit_to(label, events::PROJECTS, ()),
                Some(false) => {
                    let snapshot = self.system_resources();
                    if snapshot.updated_at_ms > 0 {
                        self.emit_to(label, events::RESOURCES, snapshot);
                    }
                }
                None => {}
            }
        }
    }

    /// Called when window `label` gains focus.
    pub fn window_focused(&self, label: &str) {
        *self.focused.lock() = label.to_owned();
        self.sync_mcp();
        let on_start_view = self
            .workspaces
            .lock()
            .get(label)
            .cloned()
            .is_some_and(|ws| ws.project.lock().is_none());
        if on_start_view {
            self.emit_to(label, events::PROJECTS, ());
        }
    }

    /// Called when window `label` is destroyed.
    pub fn window_closed(&self, label: &str) {
        self.close(label);
        self.occluded_windows.lock().remove(label);
        self.workspaces.lock().remove(label);
        self.sync_mcp();
    }

    /// Tells every window's interface `payload`.
    pub fn emit<T: Serialize + Clone>(&self, event: Event<T>, payload: T) {
        if let Some(handle) = self.handle.get() {
            event.tell(handle, payload);
        }
    }

    /// Tells only window `label`'s interface `payload`.
    pub fn emit_to<T: Serialize + Clone>(&self, label: &str, event: Event<T>, payload: T) {
        if let Some(handle) = self.handle.get() {
            event.tell_window(handle, label, payload);
        }
    }

    /// Window label currently holding the open project session that owns `run`,
    /// or `None` if that project or window has since closed.
    fn find_run_window(&self, run: RunId) -> Option<String> {
        let project_id = self.pipeline.run_project(run)?;
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        workspaces.into_iter().find_map(|ws| {
            ws.project
                .lock()
                .as_ref()
                .is_some_and(|project| project.id == project_id && run >= project.since_run)
                .then_some(ws.label.clone())
        })
    }

    /// Window label that currently has managed project `name` open, if any.
    pub fn find_project_window(&self, name: &str) -> Option<String> {
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        workspaces.into_iter().find_map(|ws| {
            ws.project
                .lock()
                .as_ref()
                .is_some_and(|project| project.name == name)
                .then_some(ws.label.clone())
        })
    }

    /// Window label that currently has project file `path` open, if any.
    pub fn find_project_path_window(&self, path: &Path) -> Option<String> {
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        workspaces.into_iter().find_map(|ws| {
            ws.project
                .lock()
                .as_ref()
                .is_some_and(|project| project.session.lock().path() == path)
                .then_some(ws.label.clone())
        })
    }

    /// Whether any window currently holds managed project `name`.
    pub fn is_project_open(&self, name: &str) -> bool {
        self.find_project_window(name).is_some()
    }

    /// Lightweight stats for managed project `name` if it is currently open in
    /// any window (whose exclusive SQLite lock prevents read-only disk reads).
    pub fn open_project_stats(&self, name: &str) -> Option<koharu_scene::ProjectFileStats> {
        let workspaces: Vec<Arc<Workspace>> = self.workspaces.lock().values().cloned().collect();
        workspaces.into_iter().find_map(|ws| {
            let guard = ws.project.lock();
            let project = guard.as_ref()?;
            (project.name == name)
                .then(|| project.session.lock().stats().ok())
                .flatten()
        })
    }

    /// Brings window `label` forward and focuses it.
    pub fn focus_window(&self, label: &str) {
        if let Some(window) = self
            .handle
            .get()
            .and_then(|handle| handle.get_window(label))
        {
            let _ = window.unminimize();
            let _ = window.show();
            let _ = window.set_focus();
        }
    }

    /// Brings the most recently focused editor window forward.
    pub fn bring_forward(&self) {
        self.focus_window(&self.active_label());
    }

    /// Opens a brand-new editor window, optionally opening managed `project`
    /// inside it. If `project` is already open in another window, focuses that
    /// window instead.
    pub async fn new_window(self: &Arc<Self>, project: Option<String>) -> Result<String> {
        if let Some(ref name) = project
            && let Some(owner) = self.find_project_window(name)
        {
            self.library.touch(name);
            self.notify_projects_changed();
            self.focus_window(&owner);
            return Ok(owner);
        }
        let handle = self
            .handle
            .get()
            .context("the app handle is not ready")?
            .clone();
        let (gpu, shared) = self
            .graphics
            .get()
            .context("graphics state is not initialized")?
            .clone();
        let session = match project.clone() {
            Some(name) => {
                let app = Arc::clone(self);
                Some((
                    name.clone(),
                    tokio::task::spawn_blocking(move || app.library.open(&name)).await??,
                ))
            }
            None => None,
        };
        let label = format!(
            "workspace-{}",
            self.next_window.fetch_add(1, Ordering::Relaxed)
        );
        let ws = Arc::new(Workspace::new(label.clone()));
        self.workspaces
            .lock()
            .insert(label.clone(), Arc::clone(&ws));
        let screen = ws.screen.clone();
        let open_handle = handle.clone();
        let (done, finished) = oneshot::channel();
        handle
            .run_on_main_thread(move || {
                let _ = done.send(screen::open(&open_handle, &screen, gpu, shared));
            })
            .map_err(anyhow::Error::from)?;
        match finished.await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                self.workspaces.lock().remove(&label);
                return Err(error);
            }
            Err(_) => {
                self.workspaces.lock().remove(&label);
                anyhow::bail!("the main thread exited before creating window {label}");
            }
        }
        if let Some((name, session)) = session {
            let app = Arc::clone(self);
            let target = label.clone();
            tokio::task::spawn_blocking(move || app.open(&target, name, session)).await??;
        }
        Ok(label)
    }

    /// Opens `files` from OS double-click / Open With in the active window (or
    /// focuses the window that already holds the `.khr` project).
    pub fn opened(self: &Arc<Self>, files: impl IntoIterator<Item = PathBuf>) {
        let files: Vec<PathBuf> = files.into_iter().collect();
        if files.is_empty() {
            return;
        }
        let app = Arc::clone(self);
        tauri::async_runtime::spawn_blocking(move || {
            let _one_at_a_time = app.opening.lock();
            let target = app.active_label();
            if let Err(error) = app.open_paths(&target, files) {
                tracing::warn!("couldn't open what the system asked: {error:#}");
            }
        });
    }

    /// Opens dropped or system-opened `.khr` projects and imports any dropped
    /// images, archives, PDFs, or folders into window `label`.
    pub fn open_paths(self: &Arc<Self>, label: &str, paths: Vec<PathBuf>) -> Result<()> {
        let (projects, pages): (Vec<_>, Vec<_>) = paths
            .into_iter()
            .map(import::resolve_path)
            .partition(|file| {
                file.extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case(EXTENSION))
            });
        let stem = |path: &Path| {
            path.file_stem()
                .or_else(|| path.file_name())
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        let mut target = label.to_owned();
        if let Some(path) = projects.last() {
            if let Some(owner) = self.find_project_path_window(path) {
                Library::touch_path(path);
                self.notify_projects_changed();
                self.focus_window(&owner);
                target = owner;
            } else {
                self.open(&target, stem(path), self.library.load(path)?)?;
            }
        }
        if !pages.is_empty() {
            let raw_name = import::default_project_name(&pages);
            let loaded = import::read_paths(pages)?;
            let needs_project = self.workspace(&target).project.lock().is_none();
            if needs_project {
                if loaded.is_empty() {
                    anyhow::bail!("there are no pages to import");
                }
                let (name, session) = self.library.create_unique(&raw_name)?;
                self.open(&target, name, session)?;
            }
            import::add(self, &target, loaded)?;
        }
        Ok(())
    }

    /// Opens managed project `name` in window `label`, or focuses whichever
    /// other window already holds it.
    pub fn open_managed(self: &Arc<Self>, label: &str, name: String) -> Result<()> {
        if let Some(owner) = self.find_project_window(&name) {
            self.library.touch(&name);
            self.notify_projects_changed();
            self.focus_window(&owner);
            return Ok(());
        }
        let session = self.library.open(&name)?;
        self.open(label, name, session)
    }

    /// Opens `session` in window `label` in place of its open project, at its
    /// first page.
    pub fn open(self: &Arc<Self>, label: &str, name: String, session: Session) -> Result<()> {
        self.close(label);
        let ws = self.workspace(label);
        let project_id = session.id();
        let since_run = self.pipeline.next_run_id();
        let page_order: Vec<PageId> = session.project().pages().map(|page| page.id).collect();
        let page = self
            .library
            .last_page(session.path())
            .filter(|saved| page_order.contains(saved))
            .or_else(|| page_order.first().copied());
        let relay = self.relay(label.to_owned(), session.subscribe());
        let session = Arc::new(Mutex::new(session));
        ws.screen.set_canvas(Some(Canvas::new(
            Arc::clone(&session),
            self.renderer.clone(),
        )));
        {
            let mut project = ws.project.lock();
            *project = Some(Project {
                id: project_id,
                name: name.clone(),
                session,
                since_run,
                page,
                page_order,
                facing: None,
                conversation: None,
                run: None,
                loading: None,
                _relay: relay,
            });
        }
        self.sync_mcp();
        self.notify_projects_changed();
        self.emit_to(label, events::PROJECT, Some(name));
        self.emit_to(label, events::PAGE, page);
        self.refresh(label)
    }

    /// Renames managed or open project `name` to `new_name`. When a window
    /// currently holds `name` open, renames its underlying `.khr` file in place
    /// without closing the project, losing undo history, or interrupting the
    /// active canvas/reader state.
    pub fn rename_project(&self, name: &str, new_name: &str) -> Result<String> {
        let trimmed = Library::validate_name(new_name)?;
        if trimmed == name {
            return Ok(trimmed);
        }
        let case_only = name.eq_ignore_ascii_case(&trimmed);
        if let Some(owner) = self.find_project_window(name) {
            if !case_only
                && let Some(other) = self.find_project_window(&trimmed)
                && other != owner
            {
                anyhow::bail!("a project named {trimmed:?} already exists");
            }
            let ws = self.workspace(&owner);
            let moved_paths = {
                let mut guard = ws.project.lock();
                if let Some(project) = guard.as_mut().filter(|p| p.name == name) {
                    let mut session = project.session.lock();
                    let old_path = session.path().to_path_buf();
                    let new_path = if old_path.parent() == Some(self.library.root()) {
                        self.library.file_path(&trimmed)?
                    } else {
                        old_path.with_file_name(format!("{trimmed}.{EXTENSION}"))
                    };
                    if !case_only && new_path.exists() {
                        anyhow::bail!("a project named {trimmed:?} already exists");
                    }
                    session.move_to(&new_path)?;
                    drop(session);
                    project.name = trimmed.clone();
                    Some((old_path, new_path))
                } else {
                    None
                }
            };
            if let Some((old_path, new_path)) = moved_paths {
                self.library.invalidate_cache(&old_path);
                self.library.rename_last_page(&old_path, &new_path);
                self.notify_projects_changed();
                self.emit_to(&owner, events::PROJECT_RENAMED, trimmed.clone());
                return Ok(trimmed);
            }
        }
        self.library.rename(name, &trimmed)?;
        self.notify_projects_changed();
        Ok(trimmed)
    }

    /// Closes window `label`'s open project, stopping only that project's runs
    /// so other windows' jobs continue uninterrupted.
    pub fn close(&self, label: &str) {
        let ws = {
            let workspaces = self.workspaces.lock();
            workspaces.get(label).cloned()
        };
        let Some(ws) = ws else {
            return;
        };
        let project = ws.project.lock().take();
        ws.screen.set_canvas(None);
        if let Some(project) = project {
            if let Some(page) = project.page {
                let path = project.session.lock().path().to_path_buf();
                self.library.save_last_page(&path, page);
            }
            let project_id = project.id;
            self.pipeline.stop_project(project_id);
            self.pipeline.close(project_id);
            self.notify_projects_changed();
            self.emit_to(label, events::PROJECT, None);
            self.emit_to(label, events::PAGE, None);
        }
        self.sync_mcp();
    }

    /// Window `label`'s open project session.
    pub fn session(&self, label: &str) -> Result<Arc<Mutex<Session>>> {
        self.workspace(label)
            .project
            .lock()
            .as_ref()
            .map(|project| Arc::clone(&project.session))
            .context("no project is open")
    }

    /// The agent's tools on `project`.
    pub fn tools(&self, project: &Project) -> Tools {
        Tools::new(
            Arc::clone(&project.session),
            self.pipeline.clone(),
            self.renderer.clone(),
        )
    }

    /// Runs `stages` on `target` in window `label`'s open project.
    pub fn process(
        &self,
        label: &str,
        target: Target,
        stages: BTreeSet<Stage>,
        config: Option<PipelineConfig>,
        skip_completed: bool,
    ) -> Result<RunId> {
        let session = self.session(label)?;
        Ok(self.pipeline.run(
            session,
            Request {
                target,
                stages,
                config,
                skip_completed,
            },
        )?)
    }

    /// Retries `run` on window `label`'s open project, resuming any halted
    /// stage in-place if still active or starting a continuation run with only
    /// its failed and unfinished steps if it ended.
    pub async fn retry_pipeline(&self, label: &str, run: RunId) -> Result<Option<RunId>> {
        let project_id = self
            .workspace(label)
            .project
            .lock()
            .as_ref()
            .map(|project| project.id)
            .context("no project is open")?;
        if self.pipeline.run_project(run) != Some(project_id) {
            return Ok(None);
        }
        Ok(self.pipeline.retry(run).await?)
    }

    /// Stops all runs of window `label`'s open project (or all runs if none is open).
    pub fn stop_window_runs(&self, label: &str) {
        let project_id = self
            .workspace(label)
            .project
            .lock()
            .as_ref()
            .map(|project| project.id);
        match project_id {
            Some(id) => self.pipeline.stop_project(id),
            None => self.pipeline.stop(),
        }
    }

    /// Pipeline events belonging to the project currently open in window `label`
    /// since it was opened there.
    pub fn pipeline_events_for(&self, label: &str) -> Vec<PipelineEvent> {
        let open = self.workspaces.lock().get(label).cloned().and_then(|ws| {
            ws.project
                .lock()
                .as_ref()
                .map(|project| (project.id, project.since_run))
        });
        match open {
            Some((project_id, since_run)) => self.pipeline.told_for(project_id, since_run),
            None => Vec::new(),
        }
    }

    /// Runs `edit` on window `label`'s open project as one undo step.
    pub fn edit(&self, label: &str, edit: Edit) -> Result<Change> {
        tracing::info!(label = %edit.label, ops = edit.ops.len(), window = label, "edit");
        Ok(self.session(label)?.lock().apply(edit)?)
    }

    fn relay(
        self: &Arc<Self>,
        label: String,
        mut changes: Receiver<Change>,
    ) -> AbortOnDropHandle<()> {
        let app = Arc::clone(self);
        AbortOnDropHandle::new(tokio::spawn(async move {
            loop {
                let mut told = Vec::new();
                let mut lagged = match changes.recv().await {
                    Ok(change) => {
                        told.push(change);
                        false
                    }
                    Err(RecvError::Lagged(_)) => true,
                    Err(RecvError::Closed) => return,
                };
                // Changes lost while draining count as lagged too: the
                // receiver skips past them, and no later recv tells of them.
                loop {
                    match changes.try_recv() {
                        Ok(change) => told.push(change),
                        Err(TryRecvError::Lagged(_)) => lagged = true,
                        Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                    }
                }
                let showing = Arc::clone(&app);
                let target = label.clone();
                let shown = tokio::task::spawn_blocking(move || {
                    let before_pages = {
                        let ws = showing.workspace(&target);
                        let project = ws.project.lock();
                        project.as_ref().map(|open| {
                            (open.page, open.facing.map(|facing| facing.page))
                        })
                    };
                    let shown = showing.settle(&target);
                    // The interface missed changes: it reads the project again.
                    if lagged {
                        let name = showing
                            .workspace(&target)
                            .project
                            .lock()
                            .as_ref()
                            .map(|open| open.name.clone());
                        showing.emit_to(&target, events::PROJECT, name);
                    }
                    let needs_render = lagged
                        || match (&before_pages, &shown) {
                            (Some((bp, bf)), Some((_, sp, sf))) => {
                                *bp != *sp
                                    || *bf != sf.map(|f| f.page)
                                    || told.iter().any(|change| {
                                        change.pages.reordered
                                            || !change.pages.added.is_empty()
                                            || !change.pages.removed.is_empty()
                                            || sp.is_some_and(|p| change.pages.changed.contains(&p))
                                            || sf.is_some_and(|f| {
                                                change.pages.changed.contains(&f.page)
                                            })
                                    })
                            }
                            _ => true,
                        };
                    for change in told {
                        showing.emit_to(&target, events::CHANGE, change);
                    }
                    if needs_render {
                        shown.map_or(Ok(()), |shown| showing.show(&target, shown))
                    } else {
                        Ok(())
                    }
                })
                .await;
                if let Err(error) = shown.map_err(anyhow::Error::from).and_then(|result| result) {
                    tracing::error!("failed to show the project in {label}: {error:#}");
                }
            }
        }))
    }

    /// Shows window `label`'s open project page as it is now.
    pub fn refresh(self: &Arc<Self>, label: &str) -> Result<()> {
        self.settle(label)
            .map_or(Ok(()), |shown| self.show(label, shown))
    }

    /// Refreshes every open window (e.g., after renderer preferences change).
    pub fn refresh_all(self: &Arc<Self>) {
        let labels: Vec<String> = self.workspaces.lock().keys().cloned().collect();
        for label in labels {
            if let Err(error) = self.refresh(&label) {
                tracing::error!("failed to show the project in {label}: {error:#}");
            }
        }
    }

    fn settle(&self, label: &str) -> Option<Shown> {
        let ws = self.workspace(label);
        let (session, page, facing, moved, project_path) = {
            let mut project = ws.project.lock();
            let project = project.as_mut()?;
            let session_guard = project.session.lock();
            let pages = session_guard.project();
            let path = session_guard.path().to_path_buf();
            drop(session_guard);
            let order: Vec<PageId> = pages.pages().map(|page| page.id).collect();
            let previous = project.page;
            let missing = previous.is_none_or(|page| pages.page(page).is_err());
            if missing {
                project.page = next_page(previous, &project.page_order, &order);
            }
            project.page_order = order;
            let moved = project.page != previous;
            if moved
                || project
                    .facing
                    .is_some_and(|facing| pages.page(facing.page).is_err())
            {
                project.facing = None;
            }
            (
                Arc::clone(&project.session),
                project.page,
                project.facing,
                moved,
                path,
            )
        };
        if moved {
            if let Some(page) = page {
                self.library.save_last_page(&project_path, page);
            }
            self.emit_to(label, events::PAGE, page);
        }
        Some((session, page, facing))
    }

    fn show(&self, label: &str, (session, page, facing): Shown) -> Result<()> {
        let screen = self.screen(label);
        match page {
            Some(page) => {
                let facing = facing
                    .map(|facing| {
                        anyhow::Ok(Facing {
                            snapshot: self.render(&session, facing.page)?,
                            side: facing.side,
                        })
                    })
                    .transpose()?;
                screen.show(self.render(&session, page)?, facing);
            }
            None => screen.set_canvas(Some(Canvas::new(session, self.renderer.clone()))),
        }
        Ok(())
    }

    fn render(&self, session: &Mutex<Session>, page: PageId) -> Result<Snapshot> {
        let session = session.lock();
        let frame = self.renderer.render(&session, page)?;
        Snapshot::new(frame, &session).context("the page is gone")
    }

    /// Carries out what a canvas gesture did in window `label`.
    pub fn handle(self: &Arc<Self>, label: &str, effects: Vec<Effect>) -> Option<Snapshot> {
        let mut edited = false;
        for effect in effects {
            let result = match effect {
                Effect::Edit(edit) => self.edit(label, edit).map(|_| edited = true),
                Effect::Selection(layers) => {
                    tracing::info!(layers = layers.len(), window = label, "selection");
                    self.emit_to(label, events::SELECTION, layers);
                    Ok(())
                }
                Effect::Camera(_) | Effect::Turn(_) => Ok(()),
                Effect::Color(color) => {
                    tracing::info!(?color, window = label, "color picked");
                    self.emit_to(label, events::COLOR, color);
                    Ok(())
                }
                Effect::BrushDiameter(diameter) => {
                    self.emit_to(label, events::BRUSH_DIAMETER, diameter);
                    Ok(())
                }
                Effect::Tool(tool) => {
                    tracing::info!(?tool, window = label, "tool picked");
                    self.emit_to(label, events::TOOL, tool);
                    Ok(())
                }
                Effect::Notice(notice) => {
                    tracing::info!(?notice, window = label, "canvas notice");
                    self.emit_to(label, events::NOTICE, notice);
                    Ok(())
                }
                Effect::Copy(text) => self
                    .clipboard(|clipboard| clipboard.set_text(text))
                    .context("the clipboard took no text"),
                Effect::Paste => self
                    .clipboard(|clipboard| clipboard.get_text())
                    .map(|text| self.screen(label).insert(text.replace("\r\n", "\n")))
                    .context("the clipboard has no text"),
                Effect::StepPage(delta) => {
                    self.emit_to(label, events::STEP_PAGE, delta);
                    Ok(())
                }
                Effect::Inpaint {
                    page,
                    layer,
                    rect,
                    mask,
                } => self
                    .process(
                        label,
                        Target::Area {
                            page,
                            area: Area { rect, pixels: mask },
                            prompt: None,
                            layer: Some(layer),
                        },
                        BTreeSet::from([Stage::Inpaint]),
                        None,
                        false,
                    )
                    .map(drop),
                Effect::Detect { page, rect } => self
                    .process(
                        label,
                        Target::Region { page, rect },
                        BTreeSet::from([Stage::Detect]),
                        None,
                        false,
                    )
                    .map(drop),
            };
            if let Err(error) = result {
                tracing::error!("failed to carry out a canvas gesture: {error:#}");
            }
        }
        if !edited {
            return None;
        }
        let ws = self.workspace(label);
        let (session, page) = {
            let project = ws.project.lock();
            let project = project.as_ref()?;
            (Arc::clone(&project.session), project.page?)
        };
        self.render(&session, page)
            .inspect_err(|error| tracing::error!("failed to show a canvas edit: {error:#}"))
            .ok()
    }
}

/// Picks the replacement page when `previous` is no longer in `new_order`:
/// prefers the first surviving page after `previous` in `old_order`, then the
/// nearest surviving page before it, and falls back to the first page.
fn next_page(
    previous: Option<PageId>,
    old_order: &[PageId],
    new_order: &[PageId],
) -> Option<PageId> {
    let Some(previous) = previous else {
        return new_order.first().copied();
    };
    if let Some(index) = old_order.iter().position(|&id| id == previous) {
        let surviving: HashSet<PageId> = new_order.iter().copied().collect();
        if let Some(&after) = old_order[index + 1..]
            .iter()
            .find(|id| surviving.contains(id))
        {
            return Some(after);
        }
        if let Some(&before) = old_order[..index]
            .iter()
            .rev()
            .find(|id| surviving.contains(id))
        {
            return Some(before);
        }
    }
    new_order.first().copied()
}

fn event_run(event: &PipelineEvent) -> RunId {
    match *event {
        PipelineEvent::Queued { run, .. }
        | PipelineEvent::BatchStarted { run, .. }
        | PipelineEvent::BatchFinished { run, .. }
        | PipelineEvent::Started { run, .. }
        | PipelineEvent::Finished { run, .. }
        | PipelineEvent::Failed { run, .. }
        | PipelineEvent::StageFailed { run, .. }
        | PipelineEvent::StageRetrying { run, .. }
        | PipelineEvent::StageRetried { run, .. }
        | PipelineEvent::Ended { run, .. } => run,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(count: usize) -> Vec<PageId> {
        (0..count)
            .map(|i| PageId(koharu_scene::Uuid::from_u128(i as u128 + 1)))
            .collect()
    }

    #[test]
    fn next_page_keeps_position_on_delete_and_falls_back_to_previous_at_end() {
        let pages = ids(5);
        // Deleting the active middle page advances to the next page in its slot.
        let without_middle = vec![pages[0], pages[1], pages[3], pages[4]];
        assert_eq!(
            next_page(Some(pages[2]), &pages, &without_middle),
            Some(pages[3])
        );

        // Deleting the last page steps back to the new last page.
        let without_last = vec![pages[0], pages[1], pages[2], pages[3]];
        assert_eq!(
            next_page(Some(pages[4]), &pages, &without_last),
            Some(pages[3])
        );

        // Deleting a range containing the active page lands on the next surviving page.
        let without_mid_range = vec![pages[0], pages[4]];
        assert_eq!(
            next_page(Some(pages[2]), &pages, &without_mid_range),
            Some(pages[4])
        );

        // Deleting the active page and everything after it steps back to the nearest surviving page.
        let without_tail = vec![pages[0], pages[1]];
        assert_eq!(
            next_page(Some(pages[2]), &pages, &without_tail),
            Some(pages[1])
        );

        // Deleting every page leaves no active page.
        assert_eq!(next_page(Some(pages[2]), &pages, &[]), None);

        // Importing into an empty project selects the first page.
        assert_eq!(next_page(None, &[], &pages), Some(pages[0]));
    }
}

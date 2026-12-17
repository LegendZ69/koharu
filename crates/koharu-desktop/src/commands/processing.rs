//! The pipeline's runs on the calling window's open project.

use std::{collections::BTreeSet, sync::Arc};

use koharu_pipeline::{Area, Event, Inpainter, PipelineConfig, RunId, Stage, Target};
use tauri::{State, Window};
use tauri_runtime_cef::CefRuntime;

use super::Result;
use crate::app::App;

/// Runs `stages` on `target` in the calling window's project; each run's
/// events go out as `pipeline` to that window. When `skip_completed` is true,
/// stages already completed on a page are skipped instead of re-run.
#[tauri::command]
#[specta::specta]
pub fn run_pipeline(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    target: Target,
    stages: Vec<Stage>,
    skip_completed: bool,
) -> Result<RunId> {
    Ok(app.process(
        window.label(),
        target,
        stages.into_iter().collect(),
        None,
        skip_completed,
    )?)
}

/// Fills the area marked on the calling window's canvas with `model`.
#[tauri::command]
#[specta::specta]
pub async fn fill(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    prompt: Option<String>,
    model: Inpainter,
) -> Result<Option<RunId>> {
    tracing::info!(prompted = prompt.is_some(), %model, window = window.label(), "fill");
    let Some((page, rect, pixels)) = app.screen(window.label()).area().await.ok().flatten() else {
        return Ok(None);
    };
    let mut config = koharu_config::get::<PipelineConfig>()?;
    config.inpainter.model = model;
    let target = Target::Area {
        page,
        area: Area { rect, pixels },
        prompt,
        layer: None,
    };
    Ok(Some(app.process(
        window.label(),
        target,
        BTreeSet::from([Stage::Inpaint]),
        Some(config),
        false,
    )?))
}

/// Retries `run` on the calling window's open project: resumes halted stages
/// in-place if still active (returning the same `RunId`), or starts a
/// continuation run with strictly the failed and unfinished steps if ended
/// (returning the new `RunId`).
#[tauri::command]
#[specta::specta]
pub async fn retry_pipeline(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    run: RunId,
) -> Result<Option<RunId>> {
    Ok(app.retry_pipeline(window.label(), run).await?)
}

/// Stops a single run when `run` is given, or every run on the calling window's
/// open project when `None`; what they finished stays.
#[tauri::command]
#[specta::specta]
pub fn stop_pipeline(app: State<'_, Arc<App>>, window: Window<CefRuntime>, run: Option<RunId>) {
    match run {
        Some(id) => app.pipeline.stop_run(id),
        None => app.stop_window_runs(window.label()),
    }
}

/// Unloads every model the pipeline loaded once the GPU's current call ends.
#[tauri::command]
#[specta::specta]
pub fn unload(app: State<'_, Arc<App>>) {
    tracing::info!("unload");
    app.pipeline.unload();
}

/// What the calling window's runs told so far, for an interface that loaded late.
#[tauri::command]
#[specta::specta]
pub fn get_pipeline_events(app: State<'_, Arc<App>>, window: Window<CefRuntime>) -> Vec<Event> {
    app.pipeline_events_for(window.label())
}

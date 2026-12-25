//! The preferences: `config.toml`'s sections, each handed to its owner when
//! saved, and each vendor's API key or sign-in.

use std::sync::Arc;

use futures::future::{AbortHandle, Abortable};
use koharu_agent::{AgentConfig, DEFAULT_PROMPT as DEFAULT_AGENT_PROMPT};
use koharu_config::secrets::SecretString;
use koharu_llm::{Model, Providers, SignInPrompt, VENDORS};
use koharu_pipeline::{
    DEFAULT_BATCH_SYSTEM_PROMPT, DEFAULT_INPAINT_PROMPT, DEFAULT_SYSTEM_PROMPT, PipelineConfig,
};
use koharu_renderer::RendererConfig;
use koharu_runtime::HardwareConfig;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri::{State, ipc::Channel};

use super::Result;
use crate::app::App;

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct Preferences {
    pub pipeline: PipelineConfig,
    pub renderer: RendererConfig,
    pub agent: AgentConfig,
    pub providers: Providers,
    #[serde(default)]
    pub hardware: HardwareConfig,
}

fn preferences() -> anyhow::Result<Preferences> {
    let mut providers: Providers = koharu_config::get()?;
    providers.prune_empty();
    let mut hardware: HardwareConfig = koharu_config::get()?;
    hardware.sanitize();
    Ok(Preferences {
        pipeline: koharu_config::get()?,
        renderer: koharu_config::get()?,
        agent: koharu_config::get()?,
        providers,
        hardware,
    })
}

#[tauri::command]
#[specta::specta]
pub fn get_preferences() -> Result<Preferences> {
    Ok(preferences()?)
}

/// Built-in default values for every preferences section so the UI can show
/// which settings were customized and reset individual settings or all of them
/// without touching OS keyring API keys or sign-ins.
#[tauri::command]
#[specta::specta]
pub fn get_default_preferences() -> Preferences {
    Preferences {
        pipeline: PipelineConfig::default(),
        renderer: RendererConfig::default(),
        agent: AgentConfig::default(),
        providers: Providers::default(),
        hardware: HardwareConfig::default(),
    }
}

/// Saves every section, hands each to its owner, and answers them as the
/// file holds them now.
#[tauri::command]
#[specta::specta]
pub async fn save_preferences(
    app: State<'_, Arc<App>>,
    preferences: Preferences,
) -> Result<Preferences> {
    let app = Arc::clone(&app);
    Ok(tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let Preferences {
            pipeline,
            renderer,
            agent,
            mut providers,
            mut hardware,
        } = preferences;
        providers.prune_empty();
        hardware.sanitize();
        koharu_config::update(|section: &mut PipelineConfig| *section = pipeline)?;
        koharu_config::update(|section: &mut RendererConfig| *section = renderer)?;
        koharu_config::update(|section: &mut AgentConfig| *section = agent)?;
        koharu_config::update(|section: &mut Providers| *section = providers)?;
        koharu_config::update(|section: &mut HardwareConfig| *section = hardware)?;
        let saved = self::preferences()?;
        app.pipeline.set_config(saved.pipeline.clone());
        app.pipeline.set_hardware_config(saved.hardware.clone());
        // The preferences are saved by now, so a page that fails to redraw
        // with them doesn't fail the save.
        app.refresh_all();
        Ok(saved)
    })
    .await??)
}

/// Built-in prompt templates shown read-only in Settings so users can inspect
/// or copy the exact wording Koharu sends.
#[derive(Clone, Debug, Serialize, Type)]
pub struct DefaultPrompts {
    pub translate_system: String,
    pub translate_batch_system: String,
    pub inpaint: String,
    pub agent_system: String,
}

#[tauri::command]
#[specta::specta]
pub fn get_default_prompts() -> DefaultPrompts {
    DefaultPrompts {
        translate_system: DEFAULT_SYSTEM_PROMPT.to_owned(),
        translate_batch_system: DEFAULT_BATCH_SYSTEM_PROMPT.to_owned(),
        inpaint: DEFAULT_INPAINT_PROMPT.to_owned(),
        agent_system: DEFAULT_AGENT_PROMPT.to_owned(),
    }
}

/// Inspects live capabilities (context/output limits, reasoning levels and
/// default, supported sampling parameters and defaults, safety filters) for a
/// `vendor/model` reference by querying the live provider API and refreshing
/// the live `models.dev` catalog overlay.
#[tauri::command]
#[specta::specta]
pub async fn check_model_capabilities(reference: String) -> Option<Model> {
    koharu_llm::inspect_model(&reference).await
}

/// Koharu's own models, and each vendor's that has a key or a sign-in.
#[tauri::command]
#[specta::specta]
pub async fn list_models() -> Vec<Model> {
    koharu_llm::models().await
}

/// Forces a live refresh of the `models.dev` catalog overlay and every
/// configured vendor's live model list.
#[tauri::command]
#[specta::specta]
pub async fn refresh_models() -> Vec<Model> {
    koharu_llm::refresh_models().await
}

/// A vendor, by rig's name, and whether its sign-in or key is stored. What
/// the user gives it, a key, a sign-in, a server, is the interface's to say.
#[derive(Clone, Debug, Serialize, Type)]
pub struct Vendor {
    pub name: String,
    pub connected: bool,
}

/// Every vendor Koharu lists models from, in its order.
#[tauri::command]
#[specta::specta]
pub async fn list_vendors() -> Result<Vec<Vendor>> {
    let mut vendors = Vec::with_capacity(VENDORS.len());
    for &name in VENDORS {
        vendors.push(Vendor {
            name: name.to_owned(),
            connected: koharu_config::secrets::get(name).await?.is_some(),
        });
    }
    Ok(vendors)
}

/// Stores `vendor`'s API key, encrypted with the key the OS credential
/// store keeps, or forgets it for `None`.
#[tauri::command]
#[specta::specta]
pub async fn set_api_key(vendor: String, key: Option<String>) -> Result<()> {
    match key {
        Some(key) => {
            koharu_llm::validate_api_key(&vendor, &key)?;
            koharu_config::secrets::set(&vendor, SecretString::from(key)).await?;
        }
        None => koharu_config::secrets::delete(&vendor).await?,
    }
    koharu_llm::clear_provider_caches(&vendor).await;
    Ok(())
}

/// The sign-in waiting for the user, which the next one or `stop_sign_in`
/// ends.
static SIGNING_IN: Mutex<Option<AbortHandle>> = Mutex::new(None);

/// Signs in to `vendor`, one that signs in, in place of the sign-in
/// waiting; `on_prompt` hears what the user must do. A stopped sign-in ends
/// without one.
#[tauri::command]
#[specta::specta]
pub async fn sign_in(vendor: String, on_prompt: Channel<SignInPrompt>) -> Result<()> {
    let (stop, stopped) = AbortHandle::new_pair();
    if let Some(waiting) = SIGNING_IN.lock().replace(stop) {
        waiting.abort();
    }
    let signed_in = koharu_llm::sign_in(&vendor, move |prompt| {
        let _ = on_prompt.send(prompt);
    });
    Ok(Abortable::new(signed_in, stopped).await.unwrap_or(Ok(()))?)
}

/// Stops the sign-in waiting for the user.
#[tauri::command]
#[specta::specta]
pub fn stop_sign_in() {
    if let Some(waiting) = SIGNING_IN.lock().take() {
        waiting.abort();
    }
}

/// Signs out of `vendor`: the vendor revokes the sign-in, and Koharu
/// deletes it.
#[tauri::command]
#[specta::specta]
pub async fn sign_out(vendor: String) -> Result<()> {
    Ok(koharu_llm::sign_out(&vendor).await?)
}

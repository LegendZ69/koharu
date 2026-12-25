//! Hosted models through rig's providers, on Koharu's HTTP client, and the
//! models each vendor lists, as rig's catalog describes them.

#[path = "anthropic.rs"]
mod anthropic_live;
pub mod batch_api;
pub(crate) mod catalog;
pub(crate) mod chatgpt;
mod copilot;
mod gemini;
mod google_auth;
pub(crate) mod grok;
mod http;
mod lm_studio;
pub(crate) mod openai_compatible;
#[path = "openrouter.rs"]
mod openrouter_live;
pub(crate) mod tokens;
pub(crate) mod vertex;
pub mod vertex_batch;

use std::{collections::BTreeMap, num::NonZeroU32};

use anyhow::{Context, Result, bail};
use koharu_config::secrets;
use rig_core::{
    catalog::{Catalog, ModelFacts, ModelSpec, ReasoningSupport},
    driver::{DynModel, Model, Transport},
    error::BoxError,
    http_client::DynHttpClient,
    operation::Completion,
    providers::{
        anthropic,
        auth::TokenStore,
        cohere, deepseek, doubleword, groq, huggingface, minimax, mistral, moonshot, ollama,
        openai::{self, wire::OpenAiWire},
        openrouter,
        registry::{ProviderConfig, ProviderId},
        together, venice, xai, xiaomimimo, zai,
    },
    wasm_compat::WasmBoxedFuture,
    wire::Wire,
};
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};

use crate::Model as KoharuModel;
pub use batch_api::{
    BatchApiUnavailable, batch_api_capability, batch_api_capability_static,
    batch_api_capability_sync, batch_api_capability_with_location, run_provider_batch,
};
pub(crate) use http::{Http, SignIn, reqwest};
pub use http::{RetryNotice, notify_retry, rate_limit_wait, with_retry_observer};
pub use tokens::TokenCountRequest;
pub use vertex_batch::{
    VertexBatchItem, VertexBatchItemOutcome, VertexBatchOptions, VertexBatchProgress,
    VertexBatchRunResult, parse_gcs_bucket, run_vertex_batch,
};

/// The vendors Koharu lists models from, by rig's names.
pub const VENDORS: &[&str] = &[
    openai::PROVIDER_NAME,
    anthropic::PROVIDER_NAME,
    gemini::PROVIDER_NAME,
    vertex::PROVIDER_NAME,
    xai::PROVIDER_NAME,
    deepseek::PROVIDER_NAME,
    minimax::PROVIDER_NAME,
    moonshot::PROVIDER_NAME,
    zai::PROVIDER_NAME,
    mistral::PROVIDER_NAME,
    xiaomimimo::PROVIDER_NAME,
    cohere::PROVIDER_NAME,
    openrouter::PROVIDER_NAME,
    // OpenCode Zen and Go, whose names rig's `opencode` module keeps to itself.
    openai::wire::OPENCODE.name,
    openai::wire::OPENCODE_GO.name,
    groq::PROVIDER_NAME,
    together::PROVIDER_NAME,
    huggingface::PROVIDER_NAME,
    venice::PROVIDER_NAME,
    doubleword::PROVIDER_NAME,
    chatgpt::PROVIDER_NAME,
    copilot::PROVIDER_NAME,
    grok::PROVIDER_NAME,
    ollama::PROVIDER_NAME,
    lm_studio::PROVIDER_NAME,
    openai_compatible::PROVIDER_NAME,
];

/// What a sign-in asks of the user: to sign in on a page, entering a code
/// there for a device code.
#[derive(Clone, Debug, Serialize, specta::Type)]
pub struct SignInPrompt {
    pub url: String,
    /// Whether the browser was opened on the page already.
    pub opened: bool,
    pub code: Option<String>,
}

/// Signs in to `vendor`, ChatGPT, GitHub Copilot or Grok, with the user's
/// plan in place of an API key, telling `prompt` what the user must do. The
/// sign-in is kept under the vendor's name, where a key would be.
pub async fn sign_in(
    vendor: &str,
    prompt: impl Fn(SignInPrompt) + Send + Sync + 'static,
) -> Result<()> {
    match vendor {
        chatgpt::PROVIDER_NAME => chatgpt::sign_in(prompt).await,
        copilot::PROVIDER_NAME => copilot::sign_in(prompt).await,
        grok::PROVIDER_NAME => grok::sign_in(prompt).await,
        gemini::PROVIDER_NAME | vertex::PROVIDER_NAME => google_auth::sign_in(vendor, prompt).await,
        _ => bail!("{vendor} takes an API key, not a sign-in"),
    }
}

/// Signs out of `vendor`, one [`sign_in`] signs in to: the vendor revokes
/// the sign-in where it can be asked to, and Koharu deletes it.
pub async fn sign_out(vendor: &str) -> Result<()> {
    clear_provider_caches(vendor).await;
    match vendor {
        chatgpt::PROVIDER_NAME => chatgpt::sign_out().await,
        copilot::PROVIDER_NAME => copilot::sign_out().await,
        grok::PROVIDER_NAME => grok::sign_out().await,
        gemini::PROVIDER_NAME | vertex::PROVIDER_NAME => google_auth::sign_out(vendor).await,
        _ => bail!("{vendor} takes an API key, not a sign-in"),
    }
}

/// Clears in-memory endpoint/routing caches for `vendor` (e.g. after updating
/// an API key or forcing a live refresh).
pub async fn clear_provider_caches(vendor: &str) {
    if vendor == gemini::PROVIDER_NAME || vendor.is_empty() {
        gemini::clear_endpoint_cache().await;
    }
    if vendor == openrouter::PROVIDER_NAME || vendor.is_empty() {
        openrouter_live::clear_batch_cache();
    }
}

/// rig's sign-in record for a vendor, kept as a secret under the key rig
/// names, the vendor's own.
struct Secrets;

impl TokenStore for Secrets {
    fn load<'a>(&'a self, key: &'a str) -> WasmBoxedFuture<'a, Result<Option<String>, BoxError>> {
        Box::pin(async move {
            Ok(secrets::get(key)
                .await?
                .map(|record| record.expose_secret().to_owned()))
        })
    }

    fn save<'a>(
        &'a self,
        key: &'a str,
        record: &'a str,
    ) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async move { Ok(secrets::set(key, SecretString::from(record)).await?) })
    }

    fn delete<'a>(&'a self, key: &'a str) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async move { Ok(secrets::delete(key).await?) })
    }
}

/// `[providers]`: where a vendor's server is when it isn't where rig, or
/// Koharu for LM Studio, puts it, as Codex's `[model_providers.<id>]` holds a
/// `base_url`. Keyed by rig's vendor name.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(transparent)]
#[derive(specta::Type)]
pub struct Providers(pub BTreeMap<String, Endpoint>);

impl Providers {
    /// Drops entries that carry no active endpoint override so empty TOML tables
    /// (such as `[providers.minimax]`) don't look like configured overrides.
    pub fn prune_empty(&mut self) {
        self.0.retain(|_, endpoint| !endpoint.is_empty());
    }
}

impl koharu_config::Section for Providers {
    const NAME: &'static str = "providers";
}

/// A vendor's server: where rig, or Koharu for LM Studio, puts it while
/// `base_url` is unset, as in an empty table.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize, specta::Type)]
pub struct Endpoint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<url::Url>,
    /// The context window, in tokens, an OpenAI-compatible server runs its
    /// models with: llama.cpp's server runs every model it serves with one
    /// `--ctx-size`, and Zed's OpenAI-compatible provider is told each model's
    /// `max_tokens`. A conversation keeps inside it; unset, inside the one the
    /// server's `/models` gives, and with neither, it grows until the server
    /// cuts it off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<NonZeroU32>,
    /// The Google Cloud project ID for Vertex AI (optional when included in the
    /// service account JSON or when using Vertex AI Express Mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// The Google Cloud location for Vertex AI, such as `global` or `us-central1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    /// Cloud Storage bucket (or `gs://bucket/prefix`) for Vertex AI Batch Inference
    /// JSONL input/output files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_bucket: Option<String>,
}

impl Endpoint {
    pub fn is_empty(&self) -> bool {
        self.base_url.is_none()
            && self.context_window.is_none()
            && self
                .project
                .as_deref()
                .is_none_or(|value| value.trim().is_empty())
            && self
                .location
                .as_deref()
                .is_none_or(|value| value.trim().is_empty())
            && self
                .batch_bucket
                .as_deref()
                .is_none_or(|value| value.trim().is_empty())
    }
}

/// The `[providers]` location for `vendor`, if configured.
pub(crate) fn provider_location(vendor: &str) -> Option<String> {
    endpoint(vendor)
        .ok()
        .flatten()
        .and_then(|ep| ep.location)
        .map(|loc| loc.trim().to_owned())
        .filter(|loc| !loc.is_empty())
}

/// Live Gemini/Vertex route hint so `Auto` batching dynamically detects
/// whether `gcp.gemini` routes through Vertex Express / Vertex OAuth vs
/// Generative Language API, and whether `vertexai` uses Express Mode API keys.
pub(crate) async fn live_gemini_route_hint(vendor: &str) -> Option<crate::GeminiRouteHint> {
    live_gemini_route_hint_for_model(vendor, None).await
}

/// Like [`live_gemini_route_hint`], prioritizing `model_id` when probing an
/// `AQ.` authorization key on `gcp.gemini`.
pub(crate) async fn live_gemini_route_hint_for_model(
    vendor: &str,
    model_id: Option<&str>,
) -> Option<crate::GeminiRouteHint> {
    match vendor {
        gemini::PROVIDER_NAME => {
            let ep = endpoint(vendor).ok().flatten();
            match gemini::resolve_target_for_model(ep.as_ref(), model_id)
                .await
                .ok()
                .flatten()?
            {
                gemini::ResolvedGeminiTarget::VertexExpress { .. } => {
                    Some(crate::GeminiRouteHint::VertexExpress)
                }
                gemini::ResolvedGeminiTarget::VertexOAuth { .. } => {
                    Some(crate::GeminiRouteHint::VertexOAuth)
                }
                gemini::ResolvedGeminiTarget::GenerativeLanguage { .. } => {
                    Some(crate::GeminiRouteHint::GenerativeLanguage)
                }
            }
        }
        vertex::PROVIDER_NAME => {
            let cred = google_auth::load_credential(vendor).await.ok().flatten()?;
            match cred {
                google_auth::GoogleCredential::ApiKey(_) => {
                    Some(crate::GeminiRouteHint::VertexExpress)
                }
                google_auth::GoogleCredential::ServiceAccount(_)
                | google_auth::GoogleCredential::AuthorizedUser(_) => {
                    Some(crate::GeminiRouteHint::VertexOAuth)
                }
            }
        }
        _ => None,
    }
}

/// The `[providers]` entry for `vendor`, if set.
fn endpoint(vendor: &str) -> Result<Option<Endpoint>> {
    let providers: Providers = koharu_config::get()?;
    Ok(providers.0.get(vendor).cloned())
}

/// Validates a raw API key or credential string before saving it for `vendor`.
pub fn validate_api_key(vendor: &str, key: &str) -> Result<()> {
    match vendor {
        gemini::PROVIDER_NAME | vertex::PROVIDER_NAME => google_auth::validate_credential(key),
        google_auth::OAUTH_CLIENT_SECRET => google_auth::validate_oauth_client(key),
        _ => Ok(()),
    }
}

/// The base URL `[providers]` sets for `vendor`, if it sets one.
fn base_url(vendor: &str) -> Result<Option<String>> {
    let providers: Providers = koharu_config::get()?;
    Ok(providers
        .0
        .get(vendor)
        .and_then(|endpoint| endpoint.base_url.as_ref())
        .map(|url| url.as_str().trim_end_matches('/').to_owned()))
}

/// The context window `[providers]` gives `vendor`'s server, if it gives one.
fn context_window(vendor: &str) -> Result<Option<u32>> {
    let providers: Providers = koharu_config::get()?;
    Ok(providers
        .0
        .get(vendor)
        .and_then(|endpoint| endpoint.context_window)
        .map(NonZeroU32::get))
}

/// The vendor's API key, stored under its rig name.
async fn key(vendor: &str) -> Result<Option<String>> {
    Ok(secrets::get(vendor)
        .await?
        .map(|key| key.expose_secret().to_owned()))
}

/// The id rig's catalog files `vendor`'s models under.
fn catalog_id(vendor: &str) -> Result<ProviderId> {
    ProviderId::catalog(vendor).with_context(|| format!("rig knows no vendor `{vendor}`"))
}

/// What rig reaches `vendor` with: the key it's configured with, the HTTP
/// client, which puts a sign-in's credential on each request, and the base
/// URL. None while the vendor needs a key or a sign-in and has none.
async fn access(vendor: &str, filed: ProviderId) -> Result<Option<(String, Http, Option<String>)>> {
    let base_url = base_url(vendor)?;
    Ok(match vendor {
        chatgpt::PROVIDER_NAME => chatgpt::http()
            .await?
            .map(|http| (String::new(), http, base_url)),
        // A business or enterprise plan has an API root of its own.
        copilot::PROVIDER_NAME => copilot::http()
            .await?
            .map(|(http, api_base)| (String::new(), http, base_url.or(api_base))),
        _ => {
            // Given a key, even an empty one, rig reads no environment
            // variable; an optional bearer then sends none.
            let key = key(vendor).await?;
            (key.is_some() || !filed.requires_credential())
                .then(|| (key.unwrap_or_default(), Http::default(), base_url))
        }
    })
}

pub(crate) async fn connect(vendor: &str, id: &str) -> Result<DynModel<Completion>> {
    match vendor {
        gemini::PROVIDER_NAME => return gemini::connect(id, endpoint(vendor)?.as_ref()).await,
        grok::PROVIDER_NAME => return grok::connect(id, base_url(vendor)?).await,
        lm_studio::PROVIDER_NAME => return lm_studio::connect(id, base_url(vendor)?).await,
        openai_compatible::PROVIDER_NAME => {
            return openai_compatible::connect(id, base_url(vendor)?, context_window(vendor)?)
                .await;
        }
        vertex::PROVIDER_NAME => {
            return vertex::connect(id, endpoint(vendor)?.as_ref()).await;
        }
        _ => {}
    }
    let filed = catalog_id(vendor)?;
    let (key, http, base_url) = access(vendor, filed)
        .await?
        .with_context(|| format!("{vendor} has no API key or sign-in"))?;
    // The model's catalog row names the family its vendor reaches it by,
    // which is the vendor's primary unless the row says otherwise: OpenCode's
    // gateways serve a model on Chat Completions, Responses or Messages.
    // OpenRouter `:batch` variants only serve `/api/v1/batches`, never
    // synchronous `/api/v1/chat/completions`, so strip `:batch` when opening a
    // real-time connection.
    let effective_id = if vendor == openrouter::PROVIDER_NAME {
        id.strip_suffix(":batch").unwrap_or(id)
    } else {
        id
    };
    let spec = spec(filed, effective_id);
    Ok(model(
        config(spec.provider, key, base_url)?,
        spec,
        DynHttpClient::new(http),
    ))
}

/// How rig reaches `filed`'s vendor, at `base_url` or its own.
fn config(filed: ProviderId, key: String, base_url: Option<String>) -> Result<ProviderConfig> {
    let config = filed
        .config(key)
        .with_context(|| format!("rig can't configure {}", filed.vendor()))?;
    Ok(match base_url {
        Some(base_url) => config.with_base_url(base_url),
        None => config,
    })
}

/// The model `spec` describes, as rig's catalog connects it, but that in the
/// Responses format its vendor is asked not to store replies, which OpenAI and
/// xAI otherwise do for 30 days.
fn model(config: ProviderConfig, spec: ModelSpec, http: DynHttpClient) -> DynModel<Completion> {
    let id = spec.id.clone();
    let live_catalog = catalog::current();
    let facts = ModelFacts::new(spec).with_catalog(&live_catalog);
    match config {
        ProviderConfig::OpenAi(config) => {
            let mut model = config.connect(http).completion(id);
            model.wire = match model.wire.with_facts(facts) {
                OpenAiWire::Responses(wire) => OpenAiWire::Responses(wire.with_store(false)),
                chat => chat,
            };
            untimed(model)
        }
        ProviderConfig::Anthropic(config) => {
            let mut model = config.connect(http).completion(id);
            model.wire = model.wire.with_facts(facts);
            untimed(model)
        }
        ProviderConfig::Gemini(config) => {
            let mut model = config.connect(http).completion(id);
            model.wire = model.wire.with_facts(facts);
            untimed(model)
        }
    }
}

/// `model`, waiting for a reply until it ends or the user stops it. rig fails a
/// streamed one that says nothing for five minutes, which a server can take to
/// load a model, read a long prompt, or think.
fn untimed<W: Wire, T: Transport<W>>(model: Model<W, T>) -> DynModel<W::Op> {
    model.with_idle_timeout(None).erase()
}

/// What the live catalog says of `id`, or nothing certain of a model newer than it.
fn spec(vendor: ProviderId, id: &str) -> ModelSpec {
    let live_catalog = catalog::current();
    catalog::lookup_spec(&live_catalog, vendor, id).unwrap_or_else(|| unlisted(vendor, id))
}

/// A model rig's catalog doesn't know: rig refuses nothing it might do, such
/// as calling tools or reading an image, which its provider refuses itself if
/// it can't, and its limits are unknown.
fn unlisted(vendor: ProviderId, id: &str) -> ModelSpec {
    let mut spec = ModelSpec::new(vendor, id)
        .with_tools(true)
        .with_reasoning(ReasoningSupport::Unknown { default: None });
    spec.input.image = true;
    spec
}

/// The models `vendor` lists, or none when it needs a key or a sign-in and
/// has none, combining live provider metadata with `live_catalog`.
pub(crate) async fn models(vendor: &str, live_catalog: &Catalog) -> Result<Vec<KoharuModel>> {
    match vendor {
        anthropic::PROVIDER_NAME => {
            return anthropic_live::models(base_url(vendor)?, live_catalog).await;
        }
        chatgpt::PROVIDER_NAME => return chatgpt::models(&reqwest()?, live_catalog).await,
        gemini::PROVIDER_NAME => {
            return gemini::models(endpoint(vendor)?.as_ref(), live_catalog).await;
        }
        grok::PROVIDER_NAME => return grok::models(base_url(vendor)?, live_catalog).await,
        lm_studio::PROVIDER_NAME => return lm_studio::models(base_url(vendor)?).await,
        openai_compatible::PROVIDER_NAME => {
            return openai_compatible::models(base_url(vendor)?, context_window(vendor)?).await;
        }
        openrouter::PROVIDER_NAME => {
            return openrouter_live::models(base_url(vendor)?, live_catalog).await;
        }
        vertex::PROVIDER_NAME => {
            return vertex::models(endpoint(vendor)?.as_ref(), live_catalog).await;
        }
        _ => {}
    }
    let filed = catalog_id(vendor)?;
    let Some((key, http, base_url)) = access(vendor, filed).await? else {
        return Ok(Vec::new());
    };
    let listed = match config(filed, key, base_url)? {
        ProviderConfig::OpenAi(config) => config.connect(http).list_models().await?,
        ProviderConfig::Anthropic(config) => config.connect(http).list_models().await?,
        ProviderConfig::Gemini(config) => config.connect(http).list_models().await?,
    };
    Ok(listed
        .into_iter()
        .filter_map(|model| {
            let found = catalog::lookup_spec(live_catalog, filed, &model.id);
            // A model the catalog knows as neither calling tools nor keeping
            // to a schema, such as an embedding or image model, writes no text
            // Koharu reads.
            if found
                .as_ref()
                .is_some_and(|spec| !spec.tools && !spec.structured_output)
            {
                return None;
            }
            let spec = found.unwrap_or_else(|| {
                let name = model.name.clone().unwrap_or_else(|| model.id.clone());
                unlisted(filed, &model.id).with_display_name(name)
            });
            let mut out = KoharuModel::from(&spec);
            out.metadata_source = "live".to_owned();
            if let Some(ctx) = model.context_length.filter(|&v| v > 0) {
                out.context_window = Some(ctx);
            }
            Some(out)
        })
        .collect())
}

/// Inspects a single hosted model live against its provider API and the
/// refreshed `live_catalog`.
pub(crate) async fn inspect_model(
    vendor: &str,
    id: &str,
    live_catalog: &Catalog,
) -> Result<Option<KoharuModel>> {
    match vendor {
        anthropic::PROVIDER_NAME => {
            return anthropic_live::inspect_model(id, base_url(vendor)?, live_catalog).await;
        }
        gemini::PROVIDER_NAME => {
            return gemini::inspect_model(id, endpoint(vendor)?.as_ref(), live_catalog).await;
        }
        openrouter::PROVIDER_NAME => {
            return openrouter_live::inspect_model(id, base_url(vendor)?, live_catalog).await;
        }
        vertex::PROVIDER_NAME => {
            return vertex::inspect_model(id, endpoint(vendor)?.as_ref(), live_catalog).await;
        }
        _ => {}
    }
    if let Ok(listed) = models(vendor, live_catalog).await {
        let target = format!("{vendor}/{id}");
        if let Some(found) = listed.into_iter().find(|m| m.reference == target) {
            return Ok(Some(found));
        }
    }
    Ok(ProviderId::catalog(vendor)
        .and_then(|provider| catalog::lookup_spec(live_catalog, provider, id))
        .map(|s| KoharuModel::from(&s)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every vendor rig configures connects in its OpenAI, Anthropic, or
    /// Gemini format, and a model the catalog doesn't list keeps its id.
    #[test]
    fn every_vendor_connects() {
        for vendor in VENDORS.iter().filter(|vendor| {
            ![
                grok::PROVIDER_NAME,
                lm_studio::PROVIDER_NAME,
                openai_compatible::PROVIDER_NAME,
                vertex::PROVIDER_NAME,
            ]
            .contains(vendor)
        }) {
            let filed = catalog_id(vendor).unwrap();
            let model = model(
                config(filed, "key".to_owned(), None).unwrap(),
                spec(filed, "a-model-from-next-year"),
                DynHttpClient::new(Http::default()),
            );
            assert_eq!(model.spec().unwrap().id, "a-model-from-next-year");
        }
    }

    /// A model newer than rig's catalog, such as a new Gemini, isn't refused
    /// a page image before its provider has a say.
    #[test]
    fn a_model_the_catalog_does_not_list_may_read_images() {
        let vendor = catalog_id(gemini::PROVIDER_NAME).unwrap();
        assert!(spec(vendor, "a-model-from-next-year").input.image);
    }

    #[test]
    fn a_listed_model_keeps_what_the_catalog_says() {
        let vendor = catalog_id(openai::PROVIDER_NAME).unwrap();
        let listed = Catalog::builtin()
            .iter()
            .find(|spec| spec.provider.vendor() == vendor.vendor() && spec.context_window.is_some())
            .unwrap();
        assert_eq!(
            spec(vendor, &listed.id).context_window,
            listed.context_window
        );
    }

    #[test]
    fn a_model_the_catalog_does_not_list_refuses_nothing() {
        let vendor = catalog_id(openai::PROVIDER_NAME).unwrap();
        let spec = spec(vendor, "a-model-from-next-year");
        assert!(spec.tools && spec.reasoning.supported());
        assert_eq!(spec.context_window, None);
    }
}

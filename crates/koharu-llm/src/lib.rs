//! Language models for Koharu, local and hosted, named, described, and
//! connected with rig's own types: a `vendor/model` reference, its
//! `ModelSpec`, and a `DynModel`.

mod batch_policy;
mod context;
mod hosted;
mod local;
mod model;
pub mod reasoning;

use anyhow::{Context as _, Result};
use rig_core::{catalog::ModelSpec, driver::DynModel, operation::Completion};

pub use batch_policy::{
    AutoBatchPolicy, DEFAULT_AUTO_MAX_TEXTS, GeminiRouteHint, ImageTokenModel, auto_batch_policy,
    auto_batch_policy_async, auto_batch_policy_for_reference,
    auto_batch_policy_for_reference_async,
};
pub use context::{Context, compaction};
pub use hosted::{
    BatchApiUnavailable, Endpoint, Providers, RetryNotice, SignInPrompt, TokenCountRequest,
    VENDORS, VertexBatchItem, VertexBatchItemOutcome, VertexBatchOptions, VertexBatchProgress,
    VertexBatchRunResult, batch_api_capability, batch_api_capability_static,
    batch_api_capability_sync, batch_api_capability_with_location, clear_provider_caches,
    notify_retry, parse_gcs_bucket, rate_limit_wait, run_provider_batch, run_vertex_batch, sign_in,
    sign_out, validate_api_key, with_retry_observer,
};
pub use local::{Local, Quantization, Sampling, Size, local};
pub use model::{
    GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES, GenerationSettings, SafetyFilter, answers, answers_with,
};
pub use rig_agent::{agent::AgentBuilder, completion::PromptError};
/// rig, whose requests and streams every model here takes and gives.
pub use rig_core as rig;

/// The vendor of the models Koharu runs itself, on llama.cpp.
pub const KOHARU: &str = "koharu";

/// The `details.kind` of a model trained only to translate, as Hugging Face's
/// pipeline tag names one. rig keeps models.dev's kinds there, such as
/// `image` and `embedding`.
pub const TRANSLATION: &str = "translation";

/// The model `reference` names, `vendor/model` as rig's `ModelSpec::reference`
/// writes it, its files fetched first for one of Koharu's own. One of those
/// may name a quantization after a colon, as Ollama's tags do
/// (`koharu/index-translate-2b:Q8_0`), and otherwise loads its first; it loads
/// with `size`, which a hosted model doesn't use.
pub async fn connect(reference: &str, size: Size) -> Result<DynModel<Completion>> {
    let (vendor, id) = reference
        .split_once('/')
        .with_context(|| format!("`{reference}` names no model: expected `vendor/model`"))?;
    match vendor {
        KOHARU => local::connect(id, size).await,
        _ => hosted::connect(vendor, id).await,
    }
}

/// Counts exact input tokens for a `vendor/model` request using the provider's
/// free token-counting API (Vertex AI `:countTokens`, Vertex AI Claude
/// `count-tokens:rawPredict`, Gemini Developer API `:countTokens`, Anthropic
/// `/v1/messages/count_tokens`, OpenAI `/v1/responses/input_tokens`).
///
/// Returns `Ok(None)` for local models and providers without a token-counting API.
pub async fn count_tokens(reference: &str, request: &TokenCountRequest<'_>) -> Result<Option<u64>> {
    let (vendor, id) = reference
        .split_once('/')
        .with_context(|| format!("`{reference}` names no model: expected `vendor/model`"))?;
    if vendor == KOHARU {
        return Ok(None);
    }
    hosted::tokens::count_tokens(vendor, id, request).await
}

/// Sampling parameter availability, bounds, and defaults for a model.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, specta::Type)]
pub struct ModelSampling {
    /// `"any"` (always accepted), `"reasoning_off"` (accepted only when
    /// reasoning is off), `"never"` (model ignores/rejects sampling overrides),
    /// or `"unknown"`.
    pub mode: String,
    /// Parameter keys accepted by this model/wire: subset of
    /// `["temperature", "top_p", "top_k", "max_tokens", "min_p",
    /// "repeat_penalty", "frequency_penalty", "presence_penalty"]`.
    pub supported: Vec<String>,
    /// Upper bound for `temperature` when known (e.g. `2.0` or `1.0`).
    pub max_temperature: Option<f64>,
    /// Model/provider default sampling values when known.
    pub default_temperature: Option<f64>,
    pub default_top_p: Option<f64>,
    pub default_top_k: Option<u32>,
    pub default_min_p: Option<f32>,
    pub default_repeat_penalty: Option<f32>,
    pub default_frequency_penalty: Option<f32>,
    pub default_presence_penalty: Option<f32>,
}

/// Official asynchronous Batch API support metadata for a model/provider.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, specta::Type)]
pub struct ModelBatchApi {
    /// Whether this model/provider + active credential supports an official
    /// asynchronous Batch API.
    pub supported: bool,
    /// Official Batch API display name (e.g. `"Vertex AI Batch Prediction"`,
    /// `"Anthropic Message Batches API"`, `"OpenAI Batch API"`).
    pub api_name: Option<String>,
    /// Official pricing discount note (e.g. `"50% off"`).
    pub discount: Option<String>,
    /// Whether a Cloud Storage `gs://` bucket must be configured (Vertex AI).
    pub requires_gcs_bucket: bool,
    /// Maximum requests per batch job when bounded by official docs.
    pub max_requests: Option<u32>,
    /// Maximum input payload size in MB when bounded by official docs.
    pub max_input_mb: Option<u32>,
    /// Human-readable reason when `supported` is `false`.
    pub unavailable_reason: Option<String>,
}

/// Dynamically detected provider policy summary used by `Batching::Auto`.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, specta::Type)]
pub struct ModelAutoBatchPolicy {
    /// Detected effective provider/wire (e.g. `"Google Vertex AI (Gemini)"`,
    /// `"OpenRouter (Anthropic)"`, `"Anthropic Messages API"`).
    pub provider_label: String,
    /// Whether a free server-side token-counting API is used.
    pub remote_token_count: bool,
    /// Whether input, thinking, and output share one unified context window.
    pub unified_context: bool,
    /// Maximum images per request when vision is supported.
    pub max_images: Option<u32>,
    /// Maximum text blocks packed per request.
    pub max_texts: u32,
    /// Safe max uncompressed JSON request payload size in MB.
    pub max_request_mb: Option<u32>,
}

/// A model the translator or the agent can use, combining live provider
/// metadata with the live `models.dev` + built-in catalog.
#[derive(Clone, Debug, serde::Serialize, specta::Type)]
pub struct Model {
    /// A `vendor/model` reference, as the preferences hold one.
    pub reference: String,
    pub name: String,
    pub vendor: String,
    /// Whether it reads images, as the translator's vision needs.
    pub images: bool,
    /// Whether it calls tools, as the agent needs.
    pub tools: bool,
    /// Maximum context / input tokens reported by the live provider or catalog.
    pub context_window: Option<u32>,
    /// Maximum output tokens reported by the live provider or catalog.
    pub max_output_tokens: Option<u32>,
    /// Whether the model supports reasoning.
    pub reasoning: bool,
    /// Verified reasoning levels (e.g. `["minimal", "low", "medium", "high", "xhigh"]`),
    /// empty when unknown or when the model does not reason.
    pub reasoning_levels: Vec<String>,
    /// Provider/model default reasoning level when known (e.g. `"high"`, `"medium"`).
    pub reasoning_default: Option<String>,
    /// Where reasoning metadata came from: `"live"`, `"listed"`, `"unknown"`, or `"none"`.
    pub reasoning_source: String,
    /// Live/catalog sampling parameter availability, bounds, and defaults.
    pub sampling: ModelSampling,
    /// Configurable safety filter levels supported by this model (empty when
    /// the provider does not expose adjustable safety thresholds).
    pub safety_filters: Vec<String>,
    /// Official asynchronous Batch API support for this model/provider.
    pub batch_api: ModelBatchApi,
    /// Dynamically detected provider policy used by `Batching::Auto`.
    pub auto_batch: ModelAutoBatchPolicy,
    /// Where this model's metadata came from: `"live"`, `"catalog"`, or `"local"`.
    pub metadata_source: String,
    /// Catalog model kind (e.g. `"translation"`), if specified.
    pub kind: Option<String>,
    /// Whether this model runs locally on the user's machine.
    pub local: bool,
    /// Input price in USD per million tokens, if known.
    pub input_price: Option<f64>,
    /// Output price in USD per million tokens, if known.
    pub output_price: Option<f64>,
}

const CANONICAL_REASONING_ORDER: &[&str] =
    &["off", "minimal", "low", "medium", "high", "xhigh", "max"];

const GEMINI_SAFETY_FILTERS: &[&str] = &[
    "default",
    "off",
    "block_only_high",
    "block_medium_and_above",
    "block_low_and_above",
];

pub(crate) fn canonical_reasoning_levels(levels: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for &canonical in CANONICAL_REASONING_ORDER {
        if levels
            .iter()
            .any(|level| level.eq_ignore_ascii_case(canonical))
        {
            out.push(canonical.to_owned());
        }
    }
    for level in levels {
        let lower = level.trim().to_ascii_lowercase();
        if !lower.is_empty() && !out.contains(&lower) {
            out.push(lower);
        }
    }
    out
}

fn effort_name(effort: rig_core::completion::Effort) -> String {
    serde_json::to_value(effort)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{effort:?}").to_ascii_lowercase())
}

fn default_gemini_reasoning_level(id: &str) -> Option<String> {
    let lower = id.to_ascii_lowercase();
    if lower.contains("flash-lite") && (lower.contains("3.1") || lower.contains("3.5")) {
        return Some("minimal".to_owned());
    }
    if lower.contains("4-neon")
        || lower.contains("4-hydrogen")
        || lower.contains("helium")
        || lower.contains("3.1-pro")
        || lower.contains("3-flash")
    {
        return Some("high".to_owned());
    }
    if batch_policy::is_gemini_4(&lower) || batch_policy::is_gemini_3(&lower) {
        return Some("medium".to_owned());
    }
    None
}

fn default_sampling_for(spec: &ModelSpec) -> ModelSampling {
    use rig_core::catalog::Sampling as CatalogSampling;

    let vendor = spec.provider.vendor();
    let id = spec.id.as_str();
    let is_gemini_wire = vendor == rig_core::providers::gemini::PROVIDER_NAME
        || (vendor == "vertexai" && id.starts_with("gemini-"));
    let is_anthropic_wire = vendor == rig_core::providers::anthropic::PROVIDER_NAME
        || (vendor == "vertexai" && id.starts_with("claude-"));

    if vendor == KOHARU {
        let card = local::catalog::entry(id).ok().map(|entry| &entry.sampling);
        return ModelSampling {
            mode: "any".to_owned(),
            supported: [
                "temperature",
                "top_p",
                "top_k",
                "max_tokens",
                "min_p",
                "repeat_penalty",
                "frequency_penalty",
                "presence_penalty",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            max_temperature: Some(2.0),
            default_temperature: card.and_then(|s| s.temperature),
            default_top_p: card.and_then(|s| s.top_p),
            default_top_k: card.and_then(|s| s.top_k),
            default_min_p: card.and_then(|s| s.min_p),
            default_repeat_penalty: card.and_then(|s| s.repeat_penalty),
            default_frequency_penalty: card.and_then(|s| s.frequency_penalty),
            default_presence_penalty: card.and_then(|s| s.presence_penalty),
        };
    }

    if is_gemini_wire {
        if batch_policy::is_gemini_4(id)
            || batch_policy::is_gemini_36_plus(id)
            || matches!(spec.sampling, Some(CatalogSampling::Never))
        {
            return ModelSampling {
                mode: "never".to_owned(),
                supported: vec!["max_tokens".to_owned()],
                max_temperature: None,
                ..ModelSampling::default()
            };
        }
        return ModelSampling {
            mode: match spec.sampling {
                Some(CatalogSampling::ReasoningOff) => "reasoning_off",
                Some(CatalogSampling::Never) => "never",
                _ => "any",
            }
            .to_owned(),
            supported: ["temperature", "top_p", "top_k", "max_tokens"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            max_temperature: Some(2.0),
            ..ModelSampling::default()
        };
    }

    let mode = match spec.sampling {
        Some(CatalogSampling::Any) => "any",
        Some(CatalogSampling::ReasoningOff) => "reasoning_off",
        Some(CatalogSampling::Never) => "never",
        _ => "any",
    };

    if mode == "never" {
        return ModelSampling {
            mode: "never".to_owned(),
            supported: vec!["max_tokens".to_owned()],
            max_temperature: None,
            ..ModelSampling::default()
        };
    }

    if is_anthropic_wire {
        return ModelSampling {
            mode: mode.to_owned(),
            supported: ["temperature", "top_p", "top_k", "max_tokens"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            max_temperature: Some(1.0),
            ..ModelSampling::default()
        };
    }

    if matches!(
        vendor,
        "openrouter" | "ollama" | "lmstudio" | "openai-compatible"
    ) {
        return ModelSampling {
            mode: mode.to_owned(),
            supported: [
                "temperature",
                "top_p",
                "top_k",
                "max_tokens",
                "min_p",
                "repeat_penalty",
                "frequency_penalty",
                "presence_penalty",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            max_temperature: Some(2.0),
            ..ModelSampling::default()
        };
    }

    ModelSampling {
        mode: mode.to_owned(),
        supported: [
            "temperature",
            "top_p",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        max_temperature: Some(2.0),
        ..ModelSampling::default()
    }
}

fn safety_filters_for(vendor: &str, id: &str) -> Vec<String> {
    if vendor == rig_core::providers::gemini::PROVIDER_NAME
        || (vendor == "vertexai" && id.starts_with("gemini-"))
    {
        GEMINI_SAFETY_FILTERS
            .iter()
            .map(|&level| level.to_owned())
            .collect()
    } else {
        Vec::new()
    }
}

impl From<&ModelSpec> for Model {
    fn from(spec: &ModelSpec) -> Self {
        use rig_core::catalog::ReasoningSupport;
        let vendor = spec.provider.vendor().to_string();
        let is_gemini_wire = vendor == rig_core::providers::gemini::PROVIDER_NAME
            || (vendor == "vertexai" && spec.id.starts_with("gemini-"));
        let (reasoning, reasoning_levels, reasoning_default, reasoning_source) =
            match &spec.reasoning {
                ReasoningSupport::None => (false, Vec::new(), None, "none".to_owned()),
                ReasoningSupport::Unknown { default } => (
                    true,
                    Vec::new(),
                    default.map(effort_name),
                    "unknown".to_owned(),
                ),
                ReasoningSupport::Listed {
                    levels,
                    can_disable,
                    default,
                    ..
                } => {
                    let mut out = Vec::with_capacity(levels.len() + usize::from(*can_disable));
                    if *can_disable {
                        out.push("off".to_owned());
                    }
                    for &level in levels {
                        let name = effort_name(level);
                        if !out.contains(&name) {
                            out.push(name);
                        }
                    }
                    let default = default.map(effort_name).or_else(|| {
                        is_gemini_wire
                            .then(|| default_gemini_reasoning_level(&spec.id))
                            .flatten()
                    });
                    (
                        true,
                        canonical_reasoning_levels(&out),
                        default,
                        "listed".to_owned(),
                    )
                }
                _ => (true, Vec::new(), None, "unknown".to_owned()),
            };
        let local = matches!(vendor.as_str(), KOHARU | "ollama" | "lmstudio");
        let metadata_source = if vendor == KOHARU { "local" } else { "catalog" }.to_owned();
        let sampling = default_sampling_for(spec);
        let safety_filters = safety_filters_for(&vendor, &spec.id);
        let vertex_location = (vendor == "vertexai")
            .then(|| hosted::provider_location(&vendor).unwrap_or_else(|| "global".to_owned()));
        let batch_api = hosted::batch_api_capability_with_location(
            &vendor,
            &spec.id,
            None,
            vertex_location.as_deref(),
            None,
        );
        let auto_batch = auto_batch_policy(spec, None, &GenerationSettings::default()).summary();
        Self {
            reference: spec.reference(),
            name: spec.display_name.clone(),
            vendor,
            images: spec.input.image,
            tools: spec.tools,
            context_window: spec.input_limit().or(spec.context_window),
            max_output_tokens: spec.output_limit().or(spec.max_output_tokens),
            reasoning,
            reasoning_levels,
            reasoning_default,
            reasoning_source,
            sampling,
            safety_filters,
            batch_api,
            auto_batch,
            metadata_source,
            kind: spec.details.kind.clone(),
            local,
            input_price: spec.pricing.as_ref().map(|pricing| pricing.input),
            output_price: spec.pricing.as_ref().map(|pricing| pricing.output),
        }
    }
}

/// Refreshes live provider-detected `batch_api` and `auto_batch` metadata on
/// `model` (e.g. Vertex AI Express API key vs OAuth/SA, `gcp.gemini` live route).
async fn enrich_model_batch_metadata(model: &mut Model) {
    let Some((_, id)) = model.reference.split_once('/') else {
        return;
    };
    let vendor = model.vendor.as_str();
    let route = hosted::live_gemini_route_hint_for_model(vendor, Some(id)).await;
    let vertex_express = route.map(|r| matches!(r, GeminiRouteHint::VertexExpress));
    let location = hosted::provider_location(vendor);
    let vertex_location = (vendor == "vertexai").then(|| location.as_deref().unwrap_or("global"));
    if vendor == rig_core::providers::gemini::PROVIDER_NAME
        && matches!(route, Some(GeminiRouteHint::VertexOAuth))
    {
        model.batch_api = ModelBatchApi {
            supported: true,
            api_name: Some("Vertex AI Batch Prediction".to_owned()),
            discount: Some("50% off".to_owned()),
            requires_gcs_bucket: true,
            max_requests: Some(hosted::vertex_batch::MAX_BATCH_REQUESTS as u32),
            max_input_mb: Some(1_000),
            unavailable_reason: None,
        };
    } else if vendor == rig_core::providers::openrouter::PROVIDER_NAME {
        model.batch_api = hosted::batch_api_capability(&model.reference).await;
    } else {
        model.batch_api = hosted::batch_api_capability_with_location(
            vendor,
            id,
            vertex_express,
            vertex_location,
            None,
        );
    }
    if let Some(policy) = AutoBatchPolicy::for_reference_with_route(
        &model.reference,
        location.as_deref(),
        route,
        None,
        &GenerationSettings::default(),
    ) {
        model.auto_batch = policy.summary();
    }
}

/// Resolves catalog metadata for a `vendor/model` reference without making a
/// network request, using the latest live `models.dev` overlay + built-in catalog.
pub fn catalog_model(reference: &str) -> Option<Model> {
    let (vendor, id) = reference.split_once('/')?;
    if vendor == KOHARU {
        return local::specs()
            .into_iter()
            .find(|spec| spec.reference() == reference || spec.id == id)
            .as_ref()
            .map(Model::from);
    }
    let catalog = hosted::catalog::current();
    let spec = rig_core::providers::registry::ProviderId::catalog(vendor)
        .and_then(|provider| hosted::catalog::lookup_spec(&catalog, provider, id))
        .or_else(|| {
            catalog.resolve(reference).ok().map(|resolved| {
                let mut spec = resolved.spec.clone();
                spec.id = id.to_owned();
                spec
            })
        })?;
    let mut model = Model::from(&spec);
    model.vendor = vendor.to_owned();
    model.reference = reference.to_owned();
    Some(model)
}

/// Inspects live capabilities (context/output limits, reasoning levels and
/// default, supported sampling parameters and defaults, safety filters) for a
/// `vendor/model` reference by querying the live provider API and refreshing
/// the live `models.dev` catalog overlay.
pub async fn inspect_model(reference: &str) -> Option<Model> {
    let (vendor, id) = reference.split_once('/')?;
    if vendor == KOHARU {
        return catalog_model(reference);
    }
    let live_catalog = hosted::catalog::refresh(true).await;
    let mut model = match hosted::inspect_model(vendor, id, &live_catalog).await {
        Ok(Some(live)) => live,
        _ => catalog_model(reference)?,
    };
    enrich_model_batch_metadata(&mut model).await;
    Some(model)
}

/// Every model the user can pick: Koharu's own, and each vendor's that has a
/// key or a sign-in. Refreshes the live `models.dev` catalog overlay (within
/// TTL) and queries each configured vendor live in parallel.
pub async fn models() -> Vec<Model> {
    models_with_refresh(false).await
}

/// Like [`models`], forcing a fresh pull of the live `models.dev` catalog
/// overlay alongside live vendor model endpoints.
pub async fn refresh_models() -> Vec<Model> {
    models_with_refresh(true).await
}

async fn models_with_refresh(force_catalog: bool) -> Vec<Model> {
    if force_catalog {
        hosted::clear_provider_caches("").await;
    }
    let live_catalog = hosted::catalog::refresh(force_catalog).await;
    let mut models: Vec<Model> = local::specs().iter().map(Model::from).collect();
    let listed = futures::future::join_all(VENDORS.iter().map(|&vendor| {
        let catalog = live_catalog.clone();
        async move { (vendor, hosted::models(vendor, &catalog).await) }
    }))
    .await;
    for (vendor, listed) in listed {
        match listed {
            Ok(mut listed) => {
                if matches!(vendor, "vertexai" | "gcp.gemini") {
                    let route = hosted::live_gemini_route_hint(vendor).await;
                    let vertex_express = route.map(|r| matches!(r, GeminiRouteHint::VertexExpress));
                    let location = hosted::provider_location(vendor);
                    let vertex_location =
                        (vendor == "vertexai").then(|| location.as_deref().unwrap_or("global"));
                    for m in &mut listed {
                        if let Some((_, id)) = m.reference.split_once('/') {
                            if vendor == "gcp.gemini"
                                && matches!(route, Some(GeminiRouteHint::VertexOAuth))
                            {
                                m.batch_api = ModelBatchApi {
                                    supported: true,
                                    api_name: Some("Vertex AI Batch Prediction".to_owned()),
                                    discount: Some("50% off".to_owned()),
                                    requires_gcs_bucket: true,
                                    max_requests: Some(
                                        hosted::vertex_batch::MAX_BATCH_REQUESTS as u32,
                                    ),
                                    max_input_mb: Some(1_000),
                                    unavailable_reason: None,
                                };
                            } else {
                                m.batch_api = hosted::batch_api_capability_with_location(
                                    vendor,
                                    id,
                                    vertex_express,
                                    vertex_location,
                                    None,
                                );
                            }
                            if let Some(policy) = AutoBatchPolicy::for_reference_with_route(
                                &m.reference,
                                location.as_deref(),
                                route,
                                None,
                                &GenerationSettings::default(),
                            ) {
                                m.auto_batch = policy.summary();
                            }
                        }
                    }
                }
                models.extend(listed);
            }
            Err(error) => tracing::warn!("couldn't list {vendor}'s models: {error:#}"),
        }
    }
    models
}

#[cfg(test)]
mod tests {
    use rig_core::{
        completion::CompletionRequest,
        providers::{anthropic::wire::AnthropicConfig, openai::OpenAIConfig},
        wire::{Body, Encoded, Mode, Wire},
    };
    use serde_json::{Value, json};

    fn body(encoded: Encoded) -> Value {
        let Body::Bytes(bytes) = encoded.request.body() else {
            panic!("a JSON body");
        };
        serde_json::from_slice(bytes).unwrap()
    }

    /// rig rewrites a schema toward strict mode for OpenAI and Claude.
    /// Koharu's schemas are written that way, with every property required,
    /// no `oneOf`, nothing beside a `$ref`, and no numeric bounds, so the
    /// rewrite must leave them as they are; a rig release that rewrites more
    /// fails here.
    #[test]
    fn rig_sends_a_strict_schema_as_it_is() {
        let text = json!({
            "type": "object",
            "properties": {
                "first": {"type": "integer"},
                "last": {"type": "integer"},
                "text": {"type": "string"},
            },
            "required": ["first", "last", "text"],
            "additionalProperties": false,
        });
        let schema = json!({
            "type": "object",
            "properties": {"texts": {"type": "array", "items": text}},
            "required": ["texts"],
            "additionalProperties": false,
        });
        let request = || {
            CompletionRequest::new("hi")
                .output_schema(schemars::Schema::try_from(schema.clone()).unwrap())
        };
        let http = rig_reqwest::ReqwestClient::from(reqwest::Client::new());
        let openai = OpenAIConfig::new("key")
            .connect(http)
            .responses("gpt-5.5")
            .wire;
        let openai = body(openai.encode(request(), Mode::Unary).unwrap());
        assert_eq!(openai.pointer("/text/format/schema"), Some(&schema));
        let claude = AnthropicConfig::new("key").completion("claude-opus-5-5");
        let claude = body(claude.encode(request(), Mode::Unary).unwrap());
        assert_eq!(
            claude.pointer("/output_config/format/schema"),
            Some(&schema)
        );
    }

    #[test]
    fn catalog_model_resolves_vertex_claude_and_deepseek_models() {
        let claude = super::catalog_model("vertexai/claude-sonnet-4-6@default")
            .expect("vertexai Claude model should resolve in builtin catalog");
        assert_eq!(claude.vendor, "vertexai");
        assert_eq!(claude.reference, "vertexai/claude-sonnet-4-6@default");
        assert!(claude.tools);

        let deepseek_id = rig_core::catalog::Catalog::builtin()
            .iter()
            .find(|spec| {
                spec.provider.vendor() == "vertexai" && spec.id.starts_with("deepseek-ai/")
            })
            .expect("vertexai DeepSeek model should exist in builtin catalog")
            .id
            .clone();
        let deepseek_ref = format!("vertexai/{deepseek_id}");
        let deepseek = super::catalog_model(&deepseek_ref)
            .expect("vertexai DeepSeek model should resolve in builtin catalog");
        assert_eq!(deepseek.vendor, "vertexai");
        assert_eq!(deepseek.reference, deepseek_ref);
    }
}

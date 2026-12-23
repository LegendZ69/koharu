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
    AutoBatchPolicy, DEFAULT_AUTO_MAX_TEXTS, ImageTokenModel, auto_batch_policy,
    auto_batch_policy_for_reference,
};
pub use context::{Context, compaction};
pub use hosted::{
    Endpoint, Providers, RetryNotice, SignInPrompt, TokenCountRequest, VENDORS, VertexBatchItem,
    VertexBatchItemOutcome, VertexBatchOptions, VertexBatchProgress, VertexBatchRunResult,
    notify_retry, parse_gcs_bucket, rate_limit_wait, run_vertex_batch, sign_in, sign_out,
    validate_api_key, with_retry_observer,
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

/// A model the translator or the agent can use, as rig's catalog describes it.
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
    /// Maximum context / input tokens reported by the provider or models.dev catalog.
    pub context_window: Option<u32>,
    /// Maximum output tokens reported by the provider or models.dev catalog.
    pub max_output_tokens: Option<u32>,
    /// Whether the model supports reasoning.
    pub reasoning: bool,
    /// Verified reasoning levels from the catalog (e.g. `["off", "low", "medium", "high"]`),
    /// empty when the catalog doesn't enumerate them or the model does not reason.
    pub reasoning_levels: Vec<String>,
    /// Where reasoning metadata came from: `"listed"`, `"unknown"`, or `"none"`.
    pub reasoning_source: String,
    /// Catalog model kind (e.g. `"translation"`), if specified.
    pub kind: Option<String>,
    /// Whether this model runs locally on the user's machine.
    pub local: bool,
    /// Input price in USD per million tokens, if known.
    pub input_price: Option<f64>,
    /// Output price in USD per million tokens, if known.
    pub output_price: Option<f64>,
}

fn effort_name(effort: rig_core::completion::Effort) -> String {
    serde_json::to_value(effort)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{effort:?}").to_ascii_lowercase())
}

impl From<&ModelSpec> for Model {
    fn from(spec: &ModelSpec) -> Self {
        use rig_core::catalog::ReasoningSupport;
        let (reasoning, reasoning_levels, reasoning_source) = match &spec.reasoning {
            ReasoningSupport::None => (false, Vec::new(), "none".to_owned()),
            ReasoningSupport::Unknown { .. } => (true, Vec::new(), "unknown".to_owned()),
            ReasoningSupport::Listed {
                levels,
                can_disable,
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
                (true, out, "listed".to_owned())
            }
            _ => (true, Vec::new(), "unknown".to_owned()),
        };
        let vendor = spec.provider.vendor().to_string();
        let local = matches!(vendor.as_str(), KOHARU | "ollama" | "lmstudio");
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
            reasoning_source,
            kind: spec.details.kind.clone(),
            local,
            input_price: spec.pricing.as_ref().map(|pricing| pricing.input),
            output_price: spec.pricing.as_ref().map(|pricing| pricing.output),
        }
    }
}

/// Resolves catalog metadata for a `vendor/model` reference without making a network request.
pub fn catalog_model(reference: &str) -> Option<Model> {
    let (vendor, id) = reference.split_once('/')?;
    if vendor == KOHARU {
        return local::specs()
            .into_iter()
            .find(|spec| spec.reference() == reference || spec.id == id)
            .as_ref()
            .map(Model::from);
    }
    let catalog = rig_core::catalog::Catalog::builtin();
    let spec = rig_core::providers::registry::ProviderId::catalog(vendor)
        .and_then(|provider| catalog.get(provider, id))
        .map(|found| found.spec)
        .or_else(|| {
            catalog
                .resolve(reference)
                .ok()
                .map(|resolved| resolved.spec)
        })
        .or_else(|| {
            (vendor == "vertexai")
                .then(|| catalog.resolve(&format!("gcp.gemini/{id}")).ok())
                .flatten()
                .map(|resolved| resolved.spec)
        })?;
    let mut model = Model::from(spec);
    model.vendor = vendor.to_owned();
    model.reference = reference.to_owned();
    Some(model)
}

/// Every model the user can pick: Koharu's own, and each vendor's that has a
/// key or a sign-in. A vendor whose list fails is left out, with the failure
/// logged.
pub async fn models() -> Vec<Model> {
    let mut models = local::specs();
    let listed = futures::future::join_all(
        VENDORS
            .iter()
            .map(|&vendor| async move { (vendor, hosted::models(vendor).await) }),
    )
    .await;
    for (vendor, listed) in listed {
        match listed {
            Ok(listed) => models.extend(listed),
            Err(error) => tracing::warn!("couldn't list {vendor}'s models: {error:#}"),
        }
    }
    models.iter().map(Model::from).collect()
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

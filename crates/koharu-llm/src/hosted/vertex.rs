//! Google Cloud Vertex AI: Express Mode (API key, Gemini models) and standard
//! GCP (Service Account JSON or Google OAuth / ADC `authorized_user` credentials,
//! project ID, and location) covering Google Gemini, Anthropic Claude, and
//! OpenAI-compatible Model-as-a-Service (DeepSeek, Llama, Qwen, GLM, Kimi,
//! Gemma, GPT-OSS, Grok) models from rig's `vertexai` catalog.

use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use anyhow::{Context as _, Result, bail};
use http::header::CONTENT_TYPE;
use rig_core::{
    catalog::{Catalog, ModelFacts, ModelSpec},
    completion::{
        Accepts, CacheRetention, CompletionRequest, Effort, LaterSystem, Media, Pairing, Reasoning,
        ReplayTarget,
        options::{Mapping, OptionFields, OptionMap, OptionPolicy},
    },
    driver::{DynModel, Model as RigModel},
    error::EncodeError,
    http_client::DynHttpClient,
    message::{Api, AssistantContent, Origin},
    operation::Completion,
    providers::{
        anthropic::{
            streaming::{MessagesDecoder, MessagesDocument, MessagesEvent},
            wire::{Addressing, AnthropicConfig, Messages, ToolInputStreaming},
        },
        gemini::{
            self as rig_gemini,
            completion::{GenerateContentWire, Route, request_body},
            streaming::{
                GenerateContentChunk, GenerateContentDecoder, document::GenerateContentResponse,
            },
        },
        openai::{
            OpenAIConfig,
            wire::{Chat as OpenAiChat, Dialect as OpenAiDialect, Quirks as OpenAiQuirks},
        },
        registry::ProviderId,
    },
    wire::{Descriptor, Encoded, Framing, Mode, Wire, WireFrame},
};
use serde_json::{Map, Value};
use tokio::sync::Mutex;

use super::{
    Endpoint, Http, catalog,
    google_auth::{
        Bearer, GoogleCredential, OAuthIdentity, gcloud_default_project, list_accessible_projects,
        load_credential,
    },
    reqwest, spec, unlisted, untimed,
};
use crate::Model;

/// rig's catalog vendor name for Vertex AI (`models.json` key `"vertexai"`).
pub(crate) const PROVIDER_NAME: &str = "vertexai";

pub(super) const GLOBAL_HOST: &str = "https://aiplatform.googleapis.com";
pub(super) const DEFAULT_LOCATION: &str = "global";
pub(super) const VERTEX_ANTHROPIC_VERSION: &str = "vertex-2023-10-16";
static VERTEX_OPENAI_OPTIONS: OptionPolicy<OpenAiChat> = OptionPolicy(vertex_openai_options);

const fn vertex_openai_dialect() -> OpenAiDialect {
    let mut quirks = OpenAiQuirks::openai();
    quirks.option_policy = &VERTEX_OPENAI_OPTIONS;
    OpenAiDialect::gateway(PROVIDER_NAME, GLOBAL_HOST, "").with_quirks(quirks)
}

const VERTEX_OPENAI: OpenAiDialect = vertex_openai_dialect();

fn vertex_openai_options(
    chat: &OpenAiChat,
    request: &CompletionRequest,
    fields: OptionFields<'_>,
) -> OptionMap {
    let model = request
        .model
        .as_deref()
        .filter(|model| !model.is_empty())
        .unwrap_or(&chat.model);
    let spec = chat.facts.for_model(PROVIDER_NAME, model);
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            vertex_openai_reasoning(spec, model, reasoning)
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
            CacheRetention::Short => Mapping::Omit("Vertex AI MaaS prompt caching is automatic"),
            CacheRetention::None | CacheRetention::Long | CacheRetention::For(_) => {
                Mapping::unsupported(
                    "Vertex AI MaaS prompt caching is automatic, with no retention setting",
                )
            }
            _ => Mapping::unsupported(
                "Vertex AI MaaS prompt caching is automatic, with no retention setting",
            ),
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, |_| {
            Mapping::unsupported("Vertex AI MaaS has no `service_tier` option")
        }),
        verbosity: Mapping::of(fields.verbosity, |_| {
            Mapping::unsupported("Vertex AI MaaS has no `verbosity` option")
        }),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, |parallel| {
            Mapping::Send(serde_json::json!({ "parallel_tool_calls": parallel }))
        }),
        top_p: Mapping::of(fields.top_p, |top_p| {
            Mapping::Send(serde_json::json!({ "top_p": top_p }))
        }),
        seed: Mapping::of(fields.seed, |seed| {
            Mapping::Send(serde_json::json!({ "seed": seed }))
        }),
        stop: Mapping::of_stop(fields.stop, |stop| {
            Mapping::Send(serde_json::json!({ "stop": stop }))
        }),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

pub(super) fn vertex_openai_reasoning(
    spec: Option<&ModelSpec>,
    model: &str,
    reasoning: &Reasoning,
) -> Mapping {
    if spec.is_some_and(|spec| !spec.reasoning.supported()) {
        return Mapping::does_not_reason(reasoning);
    }
    if matches!(reasoning, Reasoning::Budget { .. }) {
        return Mapping::unsupported(
            "Vertex AI OpenAI-compatible MaaS takes an effort level or toggle, not a token budget",
        );
    }
    if let Some(reason) = spec.and_then(|spec| spec.reasoning.refusal(reasoning)) {
        return Mapping::unsupported(reason);
    }

    let lower = model.to_ascii_lowercase();
    // Per official Vertex AI MaaS docs (`/gemini/platform/models/maas/capabilities/thinking`):
    // - GLM 5.2 disables thinking via `chat_template_kwargs: { enable_thinking: false }`.
    // - Gemma 4 enables thinking via `chat_template_kwargs: { enable_thinking: true }`.
    let uses_enable_thinking_toggle = lower.starts_with("google/gemma-4")
        || lower.starts_with("zai-org/glm-")
        || lower.starts_with("qwen/");

    match reasoning {
        Reasoning::Off => {
            if uses_enable_thinking_toggle {
                Mapping::Send(serde_json::json!({
                    "chat_template_kwargs": { "enable_thinking": false }
                }))
            } else if lower.starts_with("deepseek-ai/deepseek-v3") {
                Mapping::Send(serde_json::json!({
                    "chat_template_kwargs": { "thinking": false }
                }))
            } else {
                Mapping::Send(serde_json::json!({ "reasoning_effort": "none" }))
            }
        }
        Reasoning::Effort(effort) => {
            // DeepSeek V4.1 rejects `minimal` and `medium` even when catalog
            // effort levels are unknown (for example, offline built-in catalog).
            if lower.starts_with("deepseek-ai/deepseek-v4")
                && matches!(effort, Effort::Minimal | Effort::Medium)
            {
                return Mapping::unsupported(format!(
                    "DeepSeek V4.1 on Vertex AI takes `low`, `high`, `xhigh`, or `max`, not `{}`",
                    effort.as_str()
                ));
            }
            if lower.starts_with("google/gemma-4") {
                Mapping::Send(serde_json::json!({
                    "chat_template_kwargs": { "enable_thinking": true }
                }))
            } else if uses_enable_thinking_toggle {
                let has_listed_levels = spec
                    .and_then(|spec| spec.reasoning.levels())
                    .is_some_and(|levels| !levels.is_empty());
                if has_listed_levels {
                    Mapping::Send(serde_json::json!({
                        "chat_template_kwargs": { "enable_thinking": true },
                        "reasoning_effort": effort.as_str(),
                    }))
                } else {
                    Mapping::Send(serde_json::json!({
                        "chat_template_kwargs": { "enable_thinking": true }
                    }))
                }
            } else if lower.starts_with("deepseek-ai/deepseek-v3") {
                Mapping::Send(serde_json::json!({
                    "chat_template_kwargs": { "thinking": true }
                }))
            } else {
                Mapping::Send(serde_json::json!({ "reasoning_effort": effort.as_str() }))
            }
        }
        Reasoning::Budget { .. } => unreachable!("handled above"),
        _ => Mapping::unsupported("unsupported reasoning control for Vertex AI MaaS"),
    }
}

/// Which wire protocol serves `id` on Vertex AI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RouteKind {
    /// Native Google Gemini (`publishers/google/models/{id}:generateContent`).
    Gemini,
    /// Partner Anthropic Claude (`publishers/anthropic/models/{api_id}:rawPredict`).
    Anthropic,
    /// OpenAI-compatible Model-as-a-Service (`endpoints/openapi/chat/completions`),
    /// including DeepSeek, Llama, Qwen, GLM, Kimi, Gemma, GPT-OSS, and Grok.
    OpenAiMaas,
}

pub(super) fn route_kind(id: &str) -> Option<RouteKind> {
    if id.starts_with("gemini-") {
        Some(RouteKind::Gemini)
    } else if id.starts_with("claude-") {
        Some(RouteKind::Anthropic)
    } else if id.contains('/') {
        Some(RouteKind::OpenAiMaas)
    } else {
        None
    }
}

const PUBLISHER_LIST_TIMEOUT: Duration = Duration::from_secs(6);
const MAX_PUBLISHER_PAGES: usize = 5;

/// Whether `id` is a Vertex AI callable Gemini text/multimodal model (filtering
/// out AI-Studio-only aliases like `*-latest` as well as image, TTS, live audio,
/// embedding, deep-research, omni, and legacy 1.x models).
pub(super) fn is_vertex_gemini_text_id(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    if !lower.starts_with("gemini-") {
        return false;
    }
    if matches!(
        lower.as_str(),
        "gemini-flash" | "gemini-flash-lite" | "gemini-pro"
    ) || lower.ends_with("-latest")
    {
        return false;
    }
    ![
        "-embedding",
        "-tts",
        "-image",
        "-live",
        "-audio",
        "-robotics",
        "-deep-research",
        "-omni",
        "-nano-banana",
        "-grpc",
        "-decision",
        "-exp-",
        "gemini-1.",
        "gemini-pro-vision",
    ]
    .iter()
    .any(|excluded| lower.contains(excluded))
}

fn is_vertex_claude_id(id: &str) -> bool {
    id.starts_with("claude-")
}
/// Vertex AI REST API model id for a Claude catalog id: strips the synthetic
/// `@default` tag used for unversioned 4.6+/5.x models while preserving dated
/// revisions such as `claude-sonnet-4-5@20250929`.
pub(super) fn vertex_claude_id(id: &str) -> &str {
    id.strip_suffix("@default").unwrap_or(id)
}

/// Model id for Vertex AI Claude `count-tokens:rawPredict`, which expects the
/// base model name without `@default` or dated `@YYYYMMDD` suffixes.
pub(super) fn vertex_claude_count_id(id: &str) -> &str {
    id.split('@').next().unwrap_or(id)
}

/// Anthropic catalog lookup id for a Vertex AI Claude model id so rig's
/// Anthropic option mapping matches the right model capabilities.
fn anthropic_catalog_id(id: &str) -> String {
    vertex_claude_id(id).replace('@', "-")
}

pub(super) fn location_of(endpoint: Option<&Endpoint>) -> String {
    endpoint
        .and_then(|endpoint| endpoint.location.as_deref())
        .map(str::trim)
        .filter(|location| !location.is_empty())
        .unwrap_or(DEFAULT_LOCATION)
        .to_owned()
}

pub(super) fn project_of(endpoint: Option<&Endpoint>, identity: &OAuthIdentity) -> Result<String> {
    let embedded = match identity {
        OAuthIdentity::ServiceAccount(sa) => sa.project_id.as_deref(),
        OAuthIdentity::AuthorizedUser(user) => user.quota_project_id.as_deref(),
    };
    endpoint
        .and_then(|endpoint| endpoint.project.as_deref())
        .map(str::trim)
        .filter(|project| !project.is_empty())
        .or_else(|| embedded.map(str::trim).filter(|project| !project.is_empty()))
        .map(str::to_owned)
        .context("Vertex AI needs a GCP project ID (set Project ID in Settings → Providers or include `project_id` / `quota_project_id` in the credential JSON)")
}

pub(super) fn host_of(location: &str, base_url: Option<&str>) -> String {
    match base_url {
        Some(base_url) => base_url.trim_end_matches('/').to_owned(),
        None if location.eq_ignore_ascii_case(DEFAULT_LOCATION) => GLOBAL_HOST.to_owned(),
        None => format!("https://{location}-aiplatform.googleapis.com"),
    }
}

/// Native Google Gemini wire on Vertex AI (Express Mode or Standard GCP).
#[derive(Clone, Debug)]
struct VertexGemini {
    /// Descriptor provider name (`vertexai` or `gcp.gemini`).
    provider: &'static str,
    /// Base URL up to `/publishers/google/models` (no trailing slash).
    models_base: String,
    /// Express Mode API key (`x-goog-api-key`), or `None` when using OAuth2 Bearer.
    api_key: Option<String>,
    model: String,
    facts: ModelFacts,
}

impl GenerateContentWire for VertexGemini {
    const ROUTE: Route = Route::Vertex;

    fn provider_name(&self) -> &'static str {
        self.provider
    }

    fn wire_model(&self) -> &str {
        &self.model
    }

    fn wire_facts(&self) -> &ModelFacts {
        &self.facts
    }
}

impl Wire for VertexGemini {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = GenerateContentChunk;
    type Decoder = GenerateContentDecoder;
    type Reassembler = GenerateContentResponse;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider)
            .model(self.model.as_str())
            .facts(&self.facts)
            .replay(self)
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        let model = request.model.clone().unwrap_or_else(|| self.model.clone());
        let body = request_body(&request, self, &model, None, |_| {})?;
        let (verb, framing) = match mode {
            Mode::Unary => ("generateContent", Framing::Whole),
            Mode::Streaming => ("streamGenerateContent?alt=sse", Framing::Sse),
        };
        let uri = format!("{}/{model}:{verb}", self.models_base);
        let mut builder = http::Request::post(uri).header(CONTENT_TYPE, "application/json");
        if let Some(key) = &self.api_key {
            builder = builder.header("x-goog-api-key", key);
        }
        let request = builder.body(body.into_body())?;
        Ok(Encoded::new(request, framing))
    }

    fn decoder(&self) -> Self::Decoder {
        GenerateContentDecoder::default()
    }
}

/// Partner Anthropic Claude wire on Vertex AI (`:rawPredict` / `:streamRawPredict`).
#[derive(Clone, Debug)]
struct VertexAnthropic {
    /// Base URL up to `/publishers/anthropic/models` (no trailing slash).
    models_base: String,
    /// Catalog model id (`claude-sonnet-4-6@default`, `claude-sonnet-4-5@20250929`).
    id: String,
    /// Vertex REST path id (`claude-sonnet-4-6`, `claude-sonnet-4-5@20250929`).
    api_model: String,
    /// Underlying Anthropic Messages wire configured with `Addressing::Url`,
    /// `anthropic_version = "vertex-2023-10-16"`, and `ToolInputStreaming::Off`.
    messages: Messages,
    facts: ModelFacts,
}

impl VertexAnthropic {
    fn new(models_base: String, id: &str, spec: ModelSpec) -> Self {
        let mut config = AnthropicConfig::new(String::new()).with_version(VERTEX_ANTHROPIC_VERSION);
        config.addressing = Addressing::Url;
        // Vertex AI strictly validates Messages payloads and can reject
        // Anthropic's newer `output_config.format` and `eager_input_streaming`.
        config.dialect.quirks.supports_output_format = false;
        let max_tokens = spec.max_output_tokens.map(u64::from).or(Some(8192));
        let lookup_id = anthropic_catalog_id(id);
        let mut messages = config
            .completion(lookup_id)
            .with_tool_input_streaming(ToolInputStreaming::Off);
        messages.default_max_tokens = max_tokens;
        let live_catalog = catalog::current();
        let facts = ModelFacts::new(spec).with_catalog(&live_catalog);
        Self {
            models_base,
            id: id.to_owned(),
            api_model: vertex_claude_id(id).to_owned(),
            messages,
            facts,
        }
    }
}

impl ReplayTarget for VertexAnthropic {
    fn api(&self) -> Api {
        self.messages.api()
    }

    fn provider(&self) -> &str {
        PROVIDER_NAME
    }

    fn model(&self) -> &str {
        &self.id
    }

    fn accepts(&self, model: &str) -> Accepts {
        self.messages.accepts(&anthropic_catalog_id(model))
    }

    fn map_options(&self, request: &CompletionRequest, fields: OptionFields<'_>) -> OptionMap {
        self.messages.map_options(request, fields)
    }

    fn facts(&self) -> Option<&ModelFacts> {
        Some(&self.facts)
    }

    fn encodes(&self, model: &str, media: Media<'_>) -> bool {
        self.messages.encodes(&anthropic_catalog_id(model), media)
    }

    fn normalize_tool_call_id(&self, id: &str, model: &str, source: Option<&Origin>) -> String {
        self.messages
            .normalize_tool_call_id(id, &anthropic_catalog_id(model), source)
    }

    fn identity(&self, item: &Value) -> Map<String, Value> {
        self.messages.identity(item)
    }

    fn call_id_slot(&self) -> Option<&'static str> {
        self.messages.call_id_slot()
    }

    fn blob_slots(&self) -> &'static [&'static str] {
        self.messages.blob_slots()
    }

    fn later_system(&self, model: &str) -> LaterSystem {
        self.messages.later_system(&anthropic_catalog_id(model))
    }

    fn sends_alone(&self, block: &AssistantContent) -> bool {
        self.messages.sends_alone(block)
    }

    fn hosted_pair(&self, item: &Value) -> Option<(Pairing, String)> {
        self.messages.hosted_pair(item)
    }
}

impl Wire for VertexAnthropic {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = MessagesEvent;
    type Decoder = MessagesDecoder;
    type Reassembler = MessagesDocument;

    fn describe(&self) -> Descriptor<'_> {
        let inner = self.messages.describe();
        Descriptor::new(PROVIDER_NAME)
            .model(self.id.as_str())
            .facts(&self.facts)
            .capabilities(inner.capabilities)
            .replay(self)
    }

    #[expect(clippy::result_large_err, reason = "rig's encode error is rig's")]
    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        let api_model = request
            .model
            .as_deref()
            .map(vertex_claude_id)
            .unwrap_or(self.api_model.as_str())
            .to_owned();
        let verb = match mode {
            Mode::Unary => "rawPredict",
            Mode::Streaming => "streamRawPredict",
        };
        let uri = format!("{}/{api_model}:{verb}", self.models_base);
        self.messages.encode_with(request, mode, |prepared| {
            let mut builder = http::Request::post(uri).header(CONTENT_TYPE, "application/json");
            if !prepared.betas.is_empty() {
                builder = builder.header("anthropic-beta", prepared.betas.join(","));
            }
            Ok(builder.body(prepared.body.into_body())?)
        })
    }

    fn decoder(&self) -> Self::Decoder {
        self.messages.decoder()
    }
}

/// Connects a Vertex AI Express Mode API key to a Gemini model, keeping
/// `vendor` on the model spec so `gcp.gemini` and `vertexai` share one wire.
pub(super) fn connect_express_gemini(
    id: &str,
    api_key: String,
    vendor: ProviderId,
    base_url: Option<&str>,
) -> DynModel<Completion> {
    let live_catalog = catalog::current();
    let spec = catalog::lookup_spec(&live_catalog, vendor, id).unwrap_or_else(|| spec(vendor, id));
    let host = host_of(DEFAULT_LOCATION, base_url);
    let wire = VertexGemini {
        provider: vendor.vendor(),
        models_base: format!("{host}/v1/publishers/google/models"),
        api_key: Some(api_key),
        model: id.to_owned(),
        facts: ModelFacts::new(spec).with_catalog(&live_catalog),
    };
    untimed(RigModel::new(wire, DynHttpClient::new(Http::default())))
}

/// Connects an OAuth2 Google Cloud identity (`service_account` or
/// `authorized_user`) to a Vertex AI Gemini model, keeping `vendor` on the
/// model spec so `gcp.gemini` can seamlessly route `cloud-platform`-scoped
/// Google sign-ins through Vertex AI.
pub(super) fn connect_oauth_gemini(
    id: &str,
    identity: OAuthIdentity,
    project: String,
    vendor: ProviderId,
    base_url: Option<&str>,
) -> DynModel<Completion> {
    let live_catalog = catalog::current();
    let spec = catalog::lookup_spec(&live_catalog, vendor, id).unwrap_or_else(|| spec(vendor, id));
    let host = host_of(DEFAULT_LOCATION, base_url);
    let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
    let wire = VertexGemini {
        provider: vendor.vendor(),
        models_base: format!(
            "{host}/v1/projects/{project}/locations/{DEFAULT_LOCATION}/publishers/google/models"
        ),
        api_key: None,
        model: id.to_owned(),
        facts: ModelFacts::new(spec).with_catalog(&live_catalog),
    };
    untimed(RigModel::new(wire, DynHttpClient::new(http)))
}

/// Vertex AI Express Mode Gemini text models filed under `vendor`, merging
/// live `vertexai` and eligible `gcp.gemini` catalog entries (such as newly
/// released `gemini-helium`).
pub(super) fn express_gemini_models(vendor: ProviderId, live_catalog: &Catalog) -> Vec<Model> {
    let mut seen = HashSet::new();
    let mut listed: Vec<ModelSpec> = Vec::new();

    for entry in live_catalog
        .iter()
        .filter(|spec| spec.provider.vendor() == PROVIDER_NAME)
        .filter(|spec| {
            !spec.details.output.is_some_and(|output| output.image)
                && (spec.tools || spec.structured_output)
                && route_kind(&spec.id) == Some(RouteKind::Gemini)
        })
    {
        if seen.insert(entry.id.clone()) {
            let mut spec = entry.clone();
            spec.provider = vendor;
            listed.push(spec);
        }
    }

    for entry in live_catalog
        .iter()
        .filter(|spec| spec.provider.vendor() == rig_gemini::PROVIDER_NAME)
        .filter(|spec| {
            !spec.details.output.is_some_and(|output| output.image)
                && (spec.tools || spec.structured_output)
                && is_vertex_gemini_text_id(&spec.id)
        })
    {
        if seen.insert(entry.id.clone()) {
            let mut spec = entry.clone();
            spec.provider = vendor;
            listed.push(spec);
        }
    }

    listed.sort_by(|left, right| left.id.cmp(&right.id));
    listed.iter().map(Model::from).collect()
}

static RESOLVED_PROJECTS: Mutex<Option<HashMap<[u8; 32], String>>> = Mutex::const_new(None);

fn oauth_identity(credential: &GoogleCredential) -> Option<OAuthIdentity> {
    match credential {
        GoogleCredential::ApiKey(_) => None,
        GoogleCredential::ServiceAccount(sa) => Some(OAuthIdentity::ServiceAccount(sa.clone())),
        GoogleCredential::AuthorizedUser(user) => Some(OAuthIdentity::AuthorizedUser(user.clone())),
    }
}

async fn resolve_project(identity: &OAuthIdentity, endpoint: Option<&Endpoint>) -> Option<String> {
    if let Ok(project) = project_of(endpoint, identity) {
        return Some(project);
    }
    let fingerprint = identity.fingerprint();
    if let Some(cached) = RESOLVED_PROJECTS
        .lock()
        .await
        .as_ref()
        .and_then(|map| map.get(&fingerprint).cloned())
    {
        return Some(cached);
    }
    let discovered = match gcloud_default_project().await {
        Some(project) => Some(project),
        None => list_accessible_projects(identity).await.into_iter().next(),
    }?;
    RESOLVED_PROJECTS
        .lock()
        .await
        .get_or_insert_with(HashMap::new)
        .insert(fingerprint, discovered.clone());
    Some(discovered)
}

pub(super) async fn endpoint_with_project(
    credential: &GoogleCredential,
    endpoint: Option<&Endpoint>,
) -> Option<Endpoint> {
    let Some(identity) = oauth_identity(credential) else {
        return endpoint.cloned();
    };
    if project_of(endpoint, &identity).is_ok() {
        return endpoint.cloned();
    }
    let Some(project) = resolve_project(&identity, endpoint).await else {
        return endpoint.cloned();
    };
    let mut resolved = endpoint.cloned().unwrap_or_default();
    resolved.project = Some(project);
    Some(resolved)
}

/// Connects to Vertex AI model `id` using the configured credential and endpoint.
pub(super) async fn connect(id: &str, endpoint: Option<&Endpoint>) -> Result<DynModel<Completion>> {
    let credential = load_credential(PROVIDER_NAME)
        .await?
        .context("Vertex AI has no API key, service account, or Google sign-in configured")?;
    let resolved = endpoint_with_project(&credential, endpoint).await;
    connect_with(id, credential, resolved.as_ref())
}

fn connect_with(
    id: &str,
    credential: GoogleCredential,
    endpoint: Option<&Endpoint>,
) -> Result<DynModel<Completion>> {
    let vendor = ProviderId::catalog(PROVIDER_NAME).context("rig knows no Vertex AI vendor")?;
    let live_catalog = catalog::current();
    let spec = catalog::lookup_spec(&live_catalog, vendor, id).unwrap_or_else(|| spec(vendor, id));
    let base_url = endpoint
        .and_then(|endpoint| endpoint.base_url.as_ref())
        .map(|url| url.as_str().trim_end_matches('/'));
    let kind = route_kind(id).with_context(|| {
        format!(
            "Vertex AI model `{id}` is not a supported Gemini, Claude, or OpenAI-compatible MaaS model"
        )
    })?;

    match credential {
        GoogleCredential::ApiKey(key) => match kind {
            RouteKind::Gemini => Ok(connect_express_gemini(id, key, vendor, base_url)),
            RouteKind::Anthropic | RouteKind::OpenAiMaas => {
                bail!(
                    "`{id}` requires Google sign-in or a Vertex AI service account JSON (Express Mode API keys support Gemini models only)"
                );
            }
        },
        GoogleCredential::ServiceAccount(sa) => connect_oauth(
            id,
            spec,
            &live_catalog,
            kind,
            OAuthIdentity::ServiceAccount(sa),
            endpoint,
            base_url,
        ),
        GoogleCredential::AuthorizedUser(user) => connect_oauth(
            id,
            spec,
            &live_catalog,
            kind,
            OAuthIdentity::AuthorizedUser(user),
            endpoint,
            base_url,
        ),
    }
}

fn connect_oauth(
    id: &str,
    spec: ModelSpec,
    live_catalog: &Catalog,
    kind: RouteKind,
    identity: OAuthIdentity,
    endpoint: Option<&Endpoint>,
    base_url: Option<&str>,
) -> Result<DynModel<Completion>> {
    let project = project_of(endpoint, &identity)?;
    let location = location_of(endpoint);
    let host = host_of(&location, base_url);
    let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
    match kind {
        RouteKind::Gemini => {
            let wire = VertexGemini {
                provider: PROVIDER_NAME,
                models_base: format!(
                    "{host}/v1/projects/{project}/locations/{location}/publishers/google/models"
                ),
                api_key: None,
                model: id.to_owned(),
                facts: ModelFacts::new(spec).with_catalog(live_catalog),
            };
            Ok(untimed(RigModel::new(wire, DynHttpClient::new(http))))
        }
        RouteKind::Anthropic => {
            let wire = VertexAnthropic::new(
                format!(
                    "{host}/v1/projects/{project}/locations/{location}/publishers/anthropic/models"
                ),
                id,
                spec,
            );
            Ok(untimed(RigModel::new(wire, DynHttpClient::new(http))))
        }
        RouteKind::OpenAiMaas => {
            let openapi_base =
                format!("{host}/v1/projects/{project}/locations/{location}/endpoints/openapi");
            let mut model = OpenAIConfig::with_key(&VERTEX_OPENAI, String::new())
                .with_base_url(openapi_base)
                .connect(DynHttpClient::new(http))
                .chat(id);
            model.wire = model
                .wire
                .with_facts(ModelFacts::new(spec).with_catalog(live_catalog));
            Ok(untimed(model))
        }
    }
}

/// Lists Vertex AI models by combining the live Vertex AI Model Garden
/// Publisher API (`v1beta1/publishers/google/models` and, for OAuth/SA,
/// `publishers/anthropic/models`) with the live `models.dev` catalog overlay
/// (including newly released `gcp.gemini` models such as `gemini-helium`).
pub(super) async fn models(
    endpoint: Option<&Endpoint>,
    live_catalog: &Catalog,
) -> Result<Vec<Model>> {
    let Some(credential) = load_credential(PROVIDER_NAME).await? else {
        return Ok(Vec::new());
    };
    let resolved = endpoint_with_project(&credential, endpoint).await;
    models_live(&credential, resolved.as_ref(), live_catalog).await
}

/// Inspects a Vertex AI Gemini model live using an already-resolved HTTP
/// transport and optional API key (used by `gcp.gemini` when an `AQ.` or OAuth
/// credential routes through Vertex AI, without reading `vertexai`'s own secret).
pub(super) async fn inspect_gemini_model_with(
    http: &Http,
    api_key: Option<&str>,
    host: &str,
    id: &str,
    live_catalog: &Catalog,
) -> Model {
    let vendor = ProviderId::catalog(PROVIDER_NAME).expect("rig knows Vertex AI vendor");
    let mut model = catalog::lookup_spec(live_catalog, vendor, id)
        .map(|s| Model::from(&s))
        .unwrap_or_else(|| Model::from(&unlisted(vendor, id)));
    if fetch_publisher_model_exists(http, api_key, host, "google", id).await {
        model.metadata_source = "live".to_owned();
    }
    model
}

/// Inspects a single Vertex AI model live against the Publisher Models API
/// (falling back to the refreshed live `models.dev` catalog overlay).
pub(super) async fn inspect_model(
    id: &str,
    endpoint: Option<&Endpoint>,
    live_catalog: &Catalog,
) -> Result<Option<Model>> {
    let vendor = ProviderId::catalog(PROVIDER_NAME).context("rig knows no Vertex AI vendor")?;
    let mut model = catalog::lookup_spec(live_catalog, vendor, id)
        .map(|s| Model::from(&s))
        .unwrap_or_else(|| Model::from(&unlisted(vendor, id)));

    let Some(credential) = load_credential(PROVIDER_NAME).await? else {
        return Ok(Some(model));
    };
    let resolved = endpoint_with_project(&credential, endpoint).await;
    let ep = resolved.as_ref();
    let base_url = ep
        .and_then(|e| e.base_url.as_ref())
        .map(|u| u.as_str().trim_end_matches('/'));
    let host = host_of(DEFAULT_LOCATION, base_url);

    let (publisher, api_id) = match route_kind(id) {
        Some(RouteKind::Gemini) => ("google", id),
        Some(RouteKind::Anthropic) => ("anthropic", vertex_claude_id(id)),
        _ => return Ok(Some(model)),
    };

    let (http, api_key) = match &credential {
        GoogleCredential::ApiKey(key) if publisher == "google" => {
            (Http::default(), Some(key.as_str()))
        }
        GoogleCredential::ServiceAccount(sa) => {
            let identity = OAuthIdentity::ServiceAccount(sa.clone());
            let project = project_of(ep, &identity).ok();
            (Http::signed_in(Bearer::new(identity, project)), None)
        }
        GoogleCredential::AuthorizedUser(user) => {
            let identity = OAuthIdentity::AuthorizedUser(user.clone());
            let project = project_of(ep, &identity).ok();
            (Http::signed_in(Bearer::new(identity, project)), None)
        }
        _ => return Ok(Some(model)),
    };

    if fetch_publisher_model_exists(&http, api_key, &host, publisher, api_id).await {
        model.metadata_source = "live".to_owned();
    }
    Ok(Some(model))
}

async fn models_live(
    credential: &GoogleCredential,
    endpoint: Option<&Endpoint>,
    live_catalog: &Catalog,
) -> Result<Vec<Model>> {
    let base_url = endpoint
        .and_then(|ep| ep.base_url.as_ref())
        .map(|url| url.as_str().trim_end_matches('/'));
    let host = host_of(DEFAULT_LOCATION, base_url);

    let (express, live_google, live_anthropic) = match credential {
        GoogleCredential::ApiKey(key) => {
            let live_google =
                list_publisher_models(&Http::default(), Some(key.as_str()), &host, "google").await;
            (true, live_google, Vec::new())
        }
        GoogleCredential::ServiceAccount(sa) => {
            let identity = OAuthIdentity::ServiceAccount(sa.clone());
            let project = project_of(endpoint, &identity)?;
            let http = Http::signed_in(Bearer::new(identity, Some(project)));
            let (g, a) = tokio::join!(
                list_publisher_models(&http, None, &host, "google"),
                list_publisher_models(&http, None, &host, "anthropic"),
            );
            (false, g, a)
        }
        GoogleCredential::AuthorizedUser(user) => {
            let identity = OAuthIdentity::AuthorizedUser(user.clone());
            let project = project_of(endpoint, &identity)?;
            let http = Http::signed_in(Bearer::new(identity, Some(project)));
            let (g, a) = tokio::join!(
                list_publisher_models(&http, None, &host, "google"),
                list_publisher_models(&http, None, &host, "anthropic"),
            );
            (false, g, a)
        }
    };

    Ok(merge_vertex_models(
        express,
        live_google,
        live_anthropic,
        live_catalog,
    ))
}

fn merge_vertex_models(
    express: bool,
    live_google: Vec<String>,
    live_anthropic: Vec<String>,
    live_catalog: &Catalog,
) -> Vec<Model> {
    let Some(vendor) = ProviderId::catalog(PROVIDER_NAME) else {
        return Vec::new();
    };
    let mut by_id: HashMap<String, Model> = HashMap::new();

    // 1. Live Vertex AI Publisher Models API results (highest freshness).
    for id in live_google
        .into_iter()
        .filter(|id| is_vertex_gemini_text_id(id))
    {
        let mut model = catalog::lookup_spec(live_catalog, vendor, &id)
            .map(|s| Model::from(&s))
            .unwrap_or_else(|| {
                let display = humanize_model_id(&id);
                Model::from(&unlisted(vendor, &id).with_display_name(display))
            });
        model.metadata_source = "live".to_owned();
        by_id.insert(id, model);
    }

    if !express {
        for id in live_anthropic
            .into_iter()
            .filter(|id| is_vertex_claude_id(id))
        {
            let mut model = catalog::lookup_spec(live_catalog, vendor, &id)
                .map(|s| Model::from(&s))
                .unwrap_or_else(|| {
                    let display = humanize_model_id(&id);
                    Model::from(&unlisted(vendor, &id).with_display_name(display))
                });
            model.metadata_source = "live".to_owned();
            by_id.insert(id, model);
        }
    }

    // 2. Live `models.dev` + built-in `vertexai` catalog entries (covers MaaS
    // models like DeepSeek, Qwen, Llama, GLM, Kimi, plus any publisher models
    // when the live listing endpoint is unavailable).
    for entry in live_catalog
        .iter()
        .filter(|spec| spec.provider.vendor() == PROVIDER_NAME)
        .filter(|spec| {
            !spec.details.output.is_some_and(|output| output.image)
                && (spec.tools || spec.structured_output)
        })
        .filter(|spec| match route_kind(&spec.id) {
            Some(RouteKind::Gemini) => true,
            Some(RouteKind::Anthropic | RouteKind::OpenAiMaas) => !express,
            None => false,
        })
    {
        by_id
            .entry(entry.id.clone())
            .or_insert_with(|| Model::from(entry));
    }

    // 3. Eligible `gcp.gemini` text models from the live `models.dev` overlay
    // (e.g. newly released `gemini-helium` before `google-vertex` mirrors it).
    for entry in live_catalog
        .iter()
        .filter(|spec| spec.provider.vendor() == rig_gemini::PROVIDER_NAME)
        .filter(|spec| {
            !spec.details.output.is_some_and(|output| output.image)
                && (spec.tools || spec.structured_output)
                && is_vertex_gemini_text_id(&spec.id)
        })
    {
        by_id.entry(entry.id.clone()).or_insert_with(|| {
            let mut spec = entry.clone();
            spec.provider = vendor;
            Model::from(&spec)
        });
    }

    let mut listed: Vec<(String, Model)> = by_id.into_iter().collect();
    listed.sort_by(|(left, _), (right, _)| left.cmp(right));
    listed.into_iter().map(|(_, model)| model).collect()
}

fn humanize_model_id(id: &str) -> String {
    id.split('@')
        .next()
        .unwrap_or(id)
        .split('-')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parses one page of Vertex AI `GET /v1beta1/publishers/{publisher}/models`.
fn parse_publisher_models_page(
    body: &[u8],
    publisher: &str,
) -> Result<(Vec<String>, Option<String>)> {
    let page: Value = serde_json::from_slice(body)?;
    let prefix = format!("publishers/{publisher}/models/");
    let mut ids = Vec::new();
    if let Some(entries) = page.get("publisherModels").and_then(Value::as_array) {
        for entry in entries {
            let Some(name) = entry.get("name").and_then(Value::as_str).map(str::trim) else {
                continue;
            };
            let id = name
                .strip_prefix(&prefix)
                .or_else(|| name.rsplit_once("/models/").map(|(_, id)| id))
                .map(str::trim)
                .filter(|id| !id.is_empty());
            if let Some(id) = id {
                ids.push(id.to_owned());
            }
        }
    }
    let next = page
        .get("nextPageToken")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(str::to_owned);
    Ok((ids, next))
}

async fn list_publisher_models(
    http: &Http,
    api_key: Option<&str>,
    host: &str,
    publisher: &str,
) -> Vec<String> {
    let Ok(client) = reqwest() else {
        return Vec::new();
    };
    let host = host.trim_end_matches('/');
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut page_token: Option<String> = None;

    for _ in 0..MAX_PUBLISHER_PAGES {
        let Ok(mut url) = url::Url::parse(&format!("{host}/v1beta1/publishers/{publisher}/models"))
        else {
            break;
        };
        {
            let mut query = url.query_pairs_mut();
            query.append_pair("pageSize", "200");
            if let Some(token) = page_token.as_deref() {
                query.append_pair("pageToken", token);
            }
        }
        let mut builder = http::Request::get(url.as_str());
        if let Some(key) = api_key {
            builder = builder.header("x-goog-api-key", key);
        }
        let Ok((parts, ())) = builder.body(()).map(http::Request::into_parts) else {
            break;
        };
        let Ok(parts) = http.authorized(parts).await else {
            break;
        };
        let Ok(response) = client
            .request(parts.method, parts.uri.to_string())
            .headers(parts.headers)
            .timeout(PUBLISHER_LIST_TIMEOUT)
            .send()
            .await
        else {
            break;
        };
        if !response.status().is_success() {
            tracing::debug!(
                publisher,
                status = %response.status(),
                "Vertex AI publisher models list unavailable; using catalog fallback"
            );
            break;
        }
        let Ok(bytes) = response.bytes().await else {
            break;
        };
        let Ok((ids, next)) = parse_publisher_models_page(&bytes, publisher) else {
            break;
        };
        for id in ids {
            if seen.insert(id.clone()) {
                out.push(id);
            }
        }
        let Some(next) = next else { break };
        if page_token.as_deref() == Some(next.as_str()) {
            break;
        }
        page_token = Some(next);
    }
    out
}

async fn fetch_publisher_model_exists(
    http: &Http,
    api_key: Option<&str>,
    host: &str,
    publisher: &str,
    api_id: &str,
) -> bool {
    let Ok(client) = reqwest() else {
        return false;
    };
    let uri = format!(
        "{}/v1beta1/publishers/{publisher}/models/{api_id}",
        host.trim_end_matches('/')
    );
    let mut builder = http::Request::get(uri);
    if let Some(key) = api_key {
        builder = builder.header("x-goog-api-key", key);
    }
    let Ok((parts, ())) = builder.body(()).map(http::Request::into_parts) else {
        return false;
    };
    let Ok(parts) = http.authorized(parts).await else {
        return false;
    };
    client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .timeout(PUBLISHER_LIST_TIMEOUT)
        .send()
        .await
        .is_ok_and(|response| response.status().is_success())
}

#[cfg(test)]
fn models_for(
    credential: &GoogleCredential,
    endpoint: Option<&Endpoint>,
    live_catalog: &Catalog,
) -> Result<Vec<Model>> {
    let express = match credential {
        GoogleCredential::ApiKey(_) => true,
        GoogleCredential::ServiceAccount(sa) => {
            project_of(endpoint, &OAuthIdentity::ServiceAccount(sa.clone()))?;
            false
        }
        GoogleCredential::AuthorizedUser(user) => {
            project_of(endpoint, &OAuthIdentity::AuthorizedUser(user.clone()))?;
            false
        }
    };
    Ok(merge_vertex_models(
        express,
        Vec::new(),
        Vec::new(),
        live_catalog,
    ))
}

#[cfg(test)]
mod tests {
    use base64::{Engine as _, prelude::BASE64_URL_SAFE_NO_PAD};
    use rig_core::{
        completion::{GenerationOptions, Reasoning, ToolDefinition},
        message::ToolName,
        wire::{Body, Mode},
    };
    use serde_json::json;

    use super::*;
    use crate::hosted::google_auth::parse_credential;

    fn test_rsa_pem() -> String {
        let output = std::process::Command::new("openssl")
            .args([
                "genpkey",
                "-algorithm",
                "RSA",
                "-pkeyopt",
                "rsa_keygen_bits:2048",
            ])
            .output()
            .expect("openssl genpkey");
        assert!(output.status.success(), "openssl failed");
        String::from_utf8(output.stdout).expect("utf-8 pem")
    }

    fn test_service_account_json(project_id: Option<&str>) -> String {
        let mut object = Map::from_iter([
            ("type".to_owned(), json!("service_account")),
            (
                "client_email".to_owned(),
                json!("koharu-test@demo-project.iam.gserviceaccount.com"),
            ),
            ("private_key".to_owned(), json!(test_rsa_pem())),
            ("private_key_id".to_owned(), json!("key-123")),
        ]);
        if let Some(project) = project_id {
            object.insert("project_id".to_owned(), json!(project));
        }
        Value::Object(object).to_string()
    }

    fn test_authorized_user_json(quota_project: Option<&str>) -> String {
        let mut object = Map::from_iter([
            ("type".to_owned(), json!("authorized_user")),
            (
                "client_id".to_owned(),
                json!("123.apps.googleusercontent.com"),
            ),
            ("client_secret".to_owned(), json!("secret")),
            ("refresh_token".to_owned(), json!("1//refresh-token")),
        ]);
        if let Some(project) = quota_project {
            object.insert("quota_project_id".to_owned(), json!(project));
        }
        Value::Object(object).to_string()
    }

    fn body_json(encoded: Encoded) -> Value {
        let Body::Bytes(bytes) = encoded.request.body() else {
            panic!("expected JSON bytes body");
        };
        serde_json::from_slice(bytes).expect("valid JSON body")
    }

    #[test]
    fn credential_parsing_handles_express_key_and_fails_closed_on_bad_json() {
        assert!(matches!(
            parse_credential("AQ.Ab8RN6-express-key").unwrap(),
            GoogleCredential::ApiKey(key) if key == "AQ.Ab8RN6-express-key"
        ));
        assert!(parse_credential("   ").is_err());
        assert!(parse_credential("{not json").is_err());
        assert!(
            parse_credential(
                r#"{"type":"external_account","client_email":"a@b","private_key":"x"}"#
            )
            .is_err()
        );
        assert!(
            parse_credential(
                r#"{"type":"service_account","client_email":"a@b","private_key":"not-a-pem"}"#
            )
            .is_err()
        );
    }

    #[test]
    fn service_account_signs_rs256_jwt() {
        let raw = test_service_account_json(Some("demo-project"));
        let GoogleCredential::ServiceAccount(sa) = parse_credential(&raw).unwrap() else {
            panic!("expected service account");
        };
        let jwt = sa.sign_jwt(1_700_000_000).unwrap();
        let parts: Vec<&str> = jwt.split('.').collect();
        assert_eq!(parts.len(), 3);
        let header: Value =
            serde_json::from_slice(&BASE64_URL_SAFE_NO_PAD.decode(parts[0]).unwrap()).unwrap();
        let claims: Value =
            serde_json::from_slice(&BASE64_URL_SAFE_NO_PAD.decode(parts[1]).unwrap()).unwrap();
        assert_eq!(header["alg"], "RS256");
        assert_eq!(header["kid"], "key-123");
        assert_eq!(
            claims["iss"],
            "koharu-test@demo-project.iam.gserviceaccount.com"
        );
        assert_eq!(claims["iat"], 1_700_000_000);
        assert_eq!(claims["exp"], 1_700_003_600);
    }

    #[test]
    fn express_mode_lists_only_gemini_and_oauth_lists_claude_and_deepseek_too() {
        let builtin = Catalog::builtin();
        let express = models_for(&GoogleCredential::ApiKey("k".to_owned()), None, builtin).unwrap();
        assert!(
            express
                .iter()
                .any(|m| m.reference == "vertexai/gemini-3.8-flash")
        );
        assert!(
            !express
                .iter()
                .any(|m| m.reference.starts_with("vertexai/claude-"))
        );
        assert!(
            !express
                .iter()
                .any(|m| m.reference.starts_with("vertexai/deepseek-ai/"))
        );

        let sa = parse_credential(&test_service_account_json(Some("demo-project"))).unwrap();
        let standard = models_for(&sa, None, builtin).unwrap();
        assert!(
            standard
                .iter()
                .any(|m| m.reference == "vertexai/gemini-3.8-flash")
        );
        assert!(
            standard
                .iter()
                .any(|m| m.reference == "vertexai/claude-sonnet-4-6@default")
        );
        assert!(
            standard
                .iter()
                .any(|m| m.reference.starts_with("vertexai/deepseek-ai/"))
        );
        assert!(
            !standard
                .iter()
                .any(|m| m.reference.starts_with("vertexai/mistral-"))
        );

        let adc = parse_credential(&test_authorized_user_json(Some("adc-project"))).unwrap();
        let from_adc = models_for(&adc, None, builtin).unwrap();
        assert!(
            from_adc
                .iter()
                .any(|m| m.reference == "vertexai/claude-sonnet-4-6@default")
        );
        assert!(
            from_adc
                .iter()
                .any(|m| m.reference.starts_with("vertexai/deepseek-ai/"))
        );
    }

    #[test]
    fn vertex_merges_live_publisher_models_and_google_overlay_like_gemini_helium() {
        let raw = r#"{
            "google": {
                "models": {
                    "gemini-helium": {
                        "id": "gemini-helium",
                        "name": "Gemini Helium",
                        "reasoning": true,
                        "reasoning_options": [
                            {"type": "effort", "values": ["minimal", "low", "medium", "high", "xhigh"]}
                        ],
                        "tool_call": true,
                        "structured_output": true,
                        "temperature": true,
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 1048576, "output": 65536},
                        "cost": {"input": 1.5, "output": 7.5}
                    },
                    "gemini-flash-latest": {
                        "id": "gemini-flash-latest",
                        "name": "Gemini Flash Latest",
                        "tool_call": true,
                        "structured_output": true,
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "limit": {"context": 1048576, "output": 65536}
                    }
                }
            }
        }"#;
        let (fetched, _) = Catalog::from_models_dev(raw).unwrap();
        let merged_catalog = Catalog::builtin().with_models_dev(&fetched);

        let page = json!({
            "publisherModels": [
                {"name": "publishers/google/models/gemini-helium"},
                {"name": "publishers/google/models/gemini-5-future"},
                {"name": "publishers/google/models/imagen-4.0-generate-001"},
                {"name": "publishers/google/models/gemini-embedding-001"}
            ]
        });
        let (live_ids, next) =
            parse_publisher_models_page(page.to_string().as_bytes(), "google").unwrap();
        assert!(next.is_none());

        let models = merge_vertex_models(true, live_ids, Vec::new(), &merged_catalog);
        let helium = models
            .iter()
            .find(|m| m.reference == "vertexai/gemini-helium")
            .expect("gemini-helium must appear in Vertex AI search");
        assert_eq!(helium.name, "Gemini Helium");
        assert_eq!(helium.context_window, Some(1_048_576));
        assert_eq!(helium.max_output_tokens, Some(65_536));
        assert_eq!(
            helium.reasoning_levels,
            vec!["minimal", "low", "medium", "high", "xhigh"]
        );
        assert_eq!(helium.reasoning_default.as_deref(), Some("high"));
        assert_eq!(helium.sampling.mode, "never");
        assert_eq!(helium.metadata_source, "live");
        assert!(!helium.safety_filters.is_empty());

        // Even a brand-new publisher model not yet in models.dev is surfaced live.
        assert!(
            models
                .iter()
                .any(|m| m.reference == "vertexai/gemini-5-future")
        );
        // Non-text models & AI-Studio-only `-latest` aliases stay out.
        assert!(!models.iter().any(|m| m.reference.contains("imagen")));
        assert!(!models.iter().any(|m| m.reference.contains("embedding")));
        assert!(!models.iter().any(|m| m.reference.ends_with("-latest")));

        // Even WITHOUT live publisher API results (e.g. Express Mode key),
        // `gemini-helium` from live models.dev `google` catalog still appears!
        let express_only = merge_vertex_models(true, Vec::new(), Vec::new(), &merged_catalog);
        assert!(
            express_only
                .iter()
                .any(|m| m.reference == "vertexai/gemini-helium")
        );
    }

    #[test]
    fn express_mode_gemini_wire_builds_global_express_url_with_api_key_header() {
        let vendor = ProviderId::catalog(PROVIDER_NAME).unwrap();
        let wire = VertexGemini {
            provider: PROVIDER_NAME,
            models_base: format!("{GLOBAL_HOST}/v1/publishers/google/models"),
            api_key: Some("express-key".to_owned()),
            model: "gemini-2.5-flash".to_owned(),
            facts: ModelFacts::new(spec(vendor, "gemini-2.5-flash")),
        };
        let encoded = wire
            .encode(CompletionRequest::new("hello"), Mode::Streaming)
            .unwrap();
        assert_eq!(
            encoded.request.uri().to_string(),
            "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
        assert_eq!(encoded.request.headers()["x-goog-api-key"], "express-key");
    }

    #[test]
    fn claude_vertex_wire_strips_default_tag_puts_version_in_body_and_disables_eager_tool_streaming()
     {
        let vendor = ProviderId::catalog(PROVIDER_NAME).unwrap();
        let wire = VertexAnthropic::new(
            "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/publishers/anthropic/models".to_owned(),
            "claude-sonnet-4-6@default",
            spec(vendor, "claude-sonnet-4-6@default"),
        );
        let mut request = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Reasoning::Off));
        request.tools.push(
            ToolDefinition::new(
                ToolName::new("get_project").unwrap(),
                "Read project",
                json!({"type": "object", "properties": {}}),
            )
            .into(),
        );
        let encoded = wire.encode(request, Mode::Streaming).unwrap();
        assert_eq!(
            encoded.request.uri().to_string(),
            "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict"
        );
        assert!(encoded.request.headers().get("x-api-key").is_none());
        assert!(encoded.request.headers().get("anthropic-version").is_none());
        let body = body_json(encoded);
        assert_eq!(body["anthropic_version"], VERTEX_ANTHROPIC_VERSION);
        assert!(body.get("model").is_none());
        assert_eq!(body["stream"], true);
        assert!(body["tools"][0].get("eager_input_streaming").is_none());

        let dated = VertexAnthropic::new(
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/anthropic/models".to_owned(),
            "claude-sonnet-4-5@20250929",
            spec(vendor, "claude-sonnet-4-5@20250929"),
        );
        let encoded = dated
            .encode(CompletionRequest::new("hi"), Mode::Unary)
            .unwrap();
        assert_eq!(
            encoded.request.uri().to_string(),
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/anthropic/models/claude-sonnet-4-5@20250929:rawPredict"
        );
    }

    #[test]
    fn connect_routes_express_service_account_and_authorized_user_models() {
        let express = GoogleCredential::ApiKey("k".to_owned());
        let gemini = connect_with("gemini-2.5-flash", express.clone(), None).unwrap();
        assert_eq!(gemini.spec().unwrap().provider.vendor(), PROVIDER_NAME);
        assert!(connect_with("claude-sonnet-4-6@default", express.clone(), None).is_err());
        assert!(connect_with("deepseek-ai/deepseek-v3.2-maas", express, None).is_err());

        let endpoint = Endpoint {
            location: Some("us-central1".to_owned()),
            ..Endpoint::default()
        };
        for cred in [
            parse_credential(&test_service_account_json(Some("demo-project"))).unwrap(),
            parse_credential(&test_authorized_user_json(Some("adc-project"))).unwrap(),
        ] {
            let claude =
                connect_with("claude-sonnet-4-6@default", cred.clone(), Some(&endpoint)).unwrap();
            assert_eq!(claude.spec().unwrap().provider.vendor(), PROVIDER_NAME);
            let deepseek =
                connect_with("deepseek-ai/deepseek-v3.2-maas", cred, Some(&endpoint)).unwrap();
            assert_eq!(deepseek.spec().unwrap().provider.vendor(), PROVIDER_NAME);
        }
    }

    #[test]
    fn vertex_openai_maas_wire_maps_reasoning_and_options_for_deepseek_glm_gemma_gpt_oss_and_llama()
    {
        let raw = r#"{
            "google-vertex": {
                "models": {
                    "deepseek-ai/deepseek-v4.1-flash-maas": {
                        "id": "deepseek-ai/deepseek-v4.1-flash-maas",
                        "name": "DeepSeek V4.1 Flash",
                        "reasoning": true,
                        "reasoning_options": [
                            {"type": "toggle"},
                            {"type": "effort", "values": ["low", "high", "max"]}
                        ],
                        "interleaved": {"field": "reasoning_content"},
                        "tool_call": true,
                        "structured_output": true,
                        "temperature": true,
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 1000000, "output": 384000}
                    },
                    "openai/gpt-oss-120b-maas": {
                        "id": "openai/gpt-oss-120b-maas",
                        "name": "gpt-oss 120B",
                        "reasoning": true,
                        "reasoning_options": [
                            {"type": "effort", "values": ["low", "medium", "high"]}
                        ],
                        "interleaved": {"field": "reasoning_content"},
                        "tool_call": true,
                        "structured_output": true,
                        "temperature": true,
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "limit": {"context": 131072, "output": 131072}
                    },
                    "zai-org/glm-5.2-maas": {
                        "id": "zai-org/glm-5.2-maas",
                        "name": "GLM-5.2",
                        "reasoning": true,
                        "reasoning_options": [{"type": "toggle"}],
                        "interleaved": {"field": "reasoning_content"},
                        "tool_call": true,
                        "structured_output": true,
                        "temperature": true,
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "limit": {"context": 1000000, "output": 64000}
                    },
                    "google/gemma-4-26b-a4b-it-maas": {
                        "id": "google/gemma-4-26b-a4b-it-maas",
                        "name": "Gemma 4 26B A4B IT",
                        "reasoning": true,
                        "reasoning_options": [],
                        "interleaved": {"field": "reasoning_content"},
                        "tool_call": true,
                        "structured_output": true,
                        "temperature": true,
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 262144, "output": 128000}
                    },
                    "meta/llama-4-maverick-17b-128e-instruct-maas": {
                        "id": "meta/llama-4-maverick-17b-128e-instruct-maas",
                        "name": "Llama 4 Maverick",
                        "reasoning": false,
                        "tool_call": true,
                        "structured_output": true,
                        "temperature": true,
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 524288, "output": 8192}
                    }
                }
            }
        }"#;
        let (fetched, _) = Catalog::from_models_dev(raw).unwrap();
        let merged = Catalog::builtin().with_models_dev(&fetched);
        let vendor = ProviderId::catalog(PROVIDER_NAME).unwrap();

        let make_wire = |id: &str| {
            let model_spec =
                catalog::lookup_spec(&merged, vendor, id).unwrap_or_else(|| spec(vendor, id));
            let mut chat = OpenAIConfig::with_key(&VERTEX_OPENAI, String::new())
                .with_base_url(
                    "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
                )
                .connect(DynHttpClient::new(Http::default()))
                .chat(id);
            chat.wire = chat
                .wire
                .with_facts(ModelFacts::new(model_spec).with_catalog(&merged));
            chat.wire
        };

        // DeepSeek V4.1 Flash: max, low, high, off -> reasoning_effort; medium & budget refused.
        let deepseek = make_wire("deepseek-ai/deepseek-v4.1-flash-maas");
        for (reasoning, expected) in [
            (Reasoning::Effort(Effort::Max), "max"),
            (Reasoning::Effort(Effort::High), "high"),
            (Reasoning::Effort(Effort::Low), "low"),
            (Reasoning::Off, "none"),
        ] {
            let mut req = CompletionRequest::new("hello")
                .options(GenerationOptions::default().reasoning(reasoning));
            rig_core::completion::options::check(&deepseek, &mut req).unwrap();
            let body = body_json(deepseek.encode(req, Mode::Streaming).unwrap());
            assert_eq!(body["reasoning_effort"], expected);
        }
        let mut bad_medium = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Effort::Medium));
        assert!(rig_core::completion::options::check(&deepseek, &mut bad_medium).is_err());

        // GPT-OSS 120B: high -> reasoning_effort; off refused.
        let gpt_oss = make_wire("openai/gpt-oss-120b-maas");
        let mut req = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Effort::High));
        rig_core::completion::options::check(&gpt_oss, &mut req).unwrap();
        let body = body_json(gpt_oss.encode(req, Mode::Unary).unwrap());
        assert_eq!(body["reasoning_effort"], "high");
        let mut bad_off = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Reasoning::Off));
        assert!(rig_core::completion::options::check(&gpt_oss, &mut bad_off).is_err());

        // GLM 5.2: off -> chat_template_kwargs.enable_thinking = false.
        let glm = make_wire("zai-org/glm-5.2-maas");
        let mut req = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Reasoning::Off));
        rig_core::completion::options::check(&glm, &mut req).unwrap();
        let body = body_json(glm.encode(req, Mode::Unary).unwrap());
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);

        // Gemma 4: off/effort -> chat_template_kwargs.enable_thinking.
        let gemma = make_wire("google/gemma-4-26b-a4b-it-maas");
        let mut req = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Effort::High));
        rig_core::completion::options::check(&gemma, &mut req).unwrap();
        let body = body_json(gemma.encode(req, Mode::Unary).unwrap());
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);

        // Llama 4 Maverick (non-reasoning): off omitted, effort refused.
        let llama = make_wire("meta/llama-4-maverick-17b-128e-instruct-maas");
        let mut req = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Reasoning::Off));
        rig_core::completion::options::check(&llama, &mut req).unwrap();
        let body = body_json(llama.encode(req, Mode::Unary).unwrap());
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("chat_template_kwargs").is_none());
        let mut bad_effort = CompletionRequest::new("hello")
            .options(GenerationOptions::default().reasoning(Effort::High));
        assert!(rig_core::completion::options::check(&llama, &mut bad_effort).is_err());
    }
}

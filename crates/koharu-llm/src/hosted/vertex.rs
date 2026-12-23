//! Google Cloud Vertex AI: Express Mode (API key, Gemini models) and standard
//! GCP (Service Account JSON or Google OAuth / ADC `authorized_user` credentials,
//! project ID, and location) covering Google Gemini, Anthropic Claude, and
//! OpenAI-compatible Model-as-a-Service (DeepSeek, Llama, Qwen, GLM, Kimi,
//! Gemma, GPT-OSS, Grok) models from rig's `vertexai` catalog.

use std::collections::HashMap;

use anyhow::{Context as _, Result, bail};
use http::header::CONTENT_TYPE;
use rig_core::{
    catalog::{Catalog, ModelFacts, ModelSpec},
    completion::{
        Accepts, CompletionRequest, LaterSystem, Media, Pairing, ReplayTarget,
        options::{OptionFields, OptionMap},
    },
    driver::{DynModel, Model},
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
            completion::{GenerateContentWire, Route, request_body},
            streaming::{
                GenerateContentChunk, GenerateContentDecoder, document::GenerateContentResponse,
            },
        },
        openai::{OpenAIConfig, wire::Dialect as OpenAiDialect},
        registry::ProviderId,
    },
    wire::{Descriptor, Encoded, Framing, Mode, Wire, WireFrame},
};
use serde_json::{Map, Value};
use tokio::sync::Mutex;

use super::{
    Endpoint, Http,
    google_auth::{
        Bearer, GoogleCredential, OAuthIdentity, gcloud_default_project, list_accessible_projects,
        load_credential,
    },
    spec, untimed,
};

/// rig's catalog vendor name for Vertex AI (`models.json` key `"vertexai"`).
pub(crate) const PROVIDER_NAME: &str = "vertexai";

pub(super) const GLOBAL_HOST: &str = "https://aiplatform.googleapis.com";
pub(super) const DEFAULT_LOCATION: &str = "global";
pub(super) const VERTEX_ANTHROPIC_VERSION: &str = "vertex-2023-10-16";
const VERTEX_OPENAI: OpenAiDialect = OpenAiDialect::gateway(PROVIDER_NAME, GLOBAL_HOST, "");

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
        let facts = ModelFacts::new(spec).with_catalog(Catalog::builtin());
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
    let spec = spec(vendor, id);
    let host = host_of(DEFAULT_LOCATION, base_url);
    let wire = VertexGemini {
        provider: vendor.vendor(),
        models_base: format!("{host}/v1/publishers/google/models"),
        api_key: Some(api_key),
        model: id.to_owned(),
        facts: ModelFacts::new(spec).with_catalog(Catalog::builtin()),
    };
    untimed(Model::new(wire, DynHttpClient::new(Http::default())))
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
    let spec = spec(vendor, id);
    let host = host_of(DEFAULT_LOCATION, base_url);
    let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
    let wire = VertexGemini {
        provider: vendor.vendor(),
        models_base: format!(
            "{host}/v1/projects/{project}/locations/{DEFAULT_LOCATION}/publishers/google/models"
        ),
        api_key: None,
        model: id.to_owned(),
        facts: ModelFacts::new(spec).with_catalog(Catalog::builtin()),
    };
    untimed(Model::new(wire, DynHttpClient::new(http)))
}

/// Vertex AI Express Mode Gemini text models filed under `vendor`.
pub(super) fn express_gemini_models(vendor: ProviderId) -> Vec<ModelSpec> {
    let mut listed: Vec<ModelSpec> = Catalog::builtin()
        .iter()
        .filter(|spec| spec.provider.vendor() == PROVIDER_NAME)
        .filter(|spec| {
            !spec.details.output.is_some_and(|output| output.image)
                && (spec.tools || spec.structured_output)
                && route_kind(&spec.id) == Some(RouteKind::Gemini)
        })
        .map(|entry| {
            if vendor.vendor() == PROVIDER_NAME {
                entry.clone()
            } else {
                spec(vendor, &entry.id)
            }
        })
        .collect();
    listed.sort_by(|left, right| left.id.cmp(&right.id));
    listed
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
    let spec = spec(vendor, id);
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
            kind,
            OAuthIdentity::ServiceAccount(sa),
            endpoint,
            base_url,
        ),
        GoogleCredential::AuthorizedUser(user) => connect_oauth(
            id,
            spec,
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
                facts: ModelFacts::new(spec).with_catalog(Catalog::builtin()),
            };
            Ok(untimed(Model::new(wire, DynHttpClient::new(http))))
        }
        RouteKind::Anthropic => {
            let wire = VertexAnthropic::new(
                format!(
                    "{host}/v1/projects/{project}/locations/{location}/publishers/anthropic/models"
                ),
                id,
                spec,
            );
            Ok(untimed(Model::new(wire, DynHttpClient::new(http))))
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
                .with_facts(ModelFacts::new(spec).with_catalog(Catalog::builtin()));
            Ok(untimed(model))
        }
    }
}

/// Lists Vertex AI models from rig's catalog for the configured credential:
/// Gemini models in Express Mode, and Gemini + Claude + OpenAI-compatible MaaS
/// models (including DeepSeek) for a service account or Google sign-in / ADC.
pub(super) async fn models(endpoint: Option<&Endpoint>) -> Result<Vec<ModelSpec>> {
    let Some(credential) = load_credential(PROVIDER_NAME).await? else {
        return Ok(Vec::new());
    };
    let resolved = endpoint_with_project(&credential, endpoint).await;
    models_for(&credential, resolved.as_ref())
}

fn models_for(
    credential: &GoogleCredential,
    endpoint: Option<&Endpoint>,
) -> Result<Vec<ModelSpec>> {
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
    let mut listed: Vec<ModelSpec> = Catalog::builtin()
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
        .cloned()
        .collect();
    listed.sort_by(|left, right| left.id.cmp(&right.id));
    Ok(listed)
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
        let express = models_for(&GoogleCredential::ApiKey("k".to_owned()), None).unwrap();
        assert!(express.iter().any(|m| m.id == "gemini-3.8-flash"));
        assert!(!express.iter().any(|m| m.id.starts_with("claude-")));
        assert!(!express.iter().any(|m| m.id.starts_with("deepseek-ai/")));
        assert!(
            !express
                .iter()
                .any(|m| m.details.output.is_some_and(|output| output.image))
        );

        let sa = parse_credential(&test_service_account_json(Some("demo-project"))).unwrap();
        let standard = models_for(&sa, None).unwrap();
        assert!(standard.iter().any(|m| m.id == "gemini-3.8-flash"));
        assert!(standard.iter().any(|m| m.id == "claude-sonnet-4-6@default"));
        assert!(standard.iter().any(|m| m.id.starts_with("deepseek-ai/")));
        assert!(!standard.iter().any(|m| m.id.starts_with("mistral-")));

        let adc = parse_credential(&test_authorized_user_json(Some("adc-project"))).unwrap();
        let from_adc = models_for(&adc, None).unwrap();
        assert!(from_adc.iter().any(|m| m.id == "claude-sonnet-4-6@default"));
        assert!(from_adc.iter().any(|m| m.id.starts_with("deepseek-ai/")));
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
}

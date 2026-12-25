//! Google Gemini (`gcp.gemini`): lists models from the Generative Language API
//! with resilient parsing, falls back to rig's catalog only after verifying the
//! credential against `:countTokens` when `/v1beta/models` is unavailable or
//! unreadable, and routes Vertex AI Express Mode (`AQ.…`) keys through Vertex's
//! Express endpoint when `generativelanguage.googleapis.com` rejects them with
//! `ACCESS_TOKEN_TYPE_UNSUPPORTED`.

use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use anyhow::{Context as _, Result, anyhow, bail};
use futures::TryStreamExt as _;
use http::{StatusCode, header::CONTENT_TYPE};
use rig_core::{
    catalog::{Catalog, ModelSpec},
    driver::DynModel,
    http_client::{self, DynHttpClient, HttpClientExt as _, RequestBody},
    operation::Completion,
    providers::{gemini::BASE_URL, registry::ProviderId},
};
use ring::digest::{SHA256, digest};
use serde_json::Value;
use tokio::sync::Mutex;

use super::{
    Endpoint, Http, Providers, catalog, catalog_id, config,
    google_auth::{
        Bearer, GoogleCredential, OAuthIdentity, gcloud_default_project, list_accessible_projects,
        load_credential,
    },
    model, reqwest, spec, unlisted, vertex,
};
use crate::Model;

pub(super) use rig_core::providers::gemini::PROVIDER_NAME;

const VERTEX_EXPRESS_HOST: &str = "https://aiplatform.googleapis.com";
const PROBE_MODELS: &[&str] = &[
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
];
const PROBE_BODY: &[u8] = br#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_PAGES: usize = 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ApiKeyEndpoint {
    GenerativeLanguage,
    VertexExpress,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProbeOutcome {
    /// Endpoint explicitly accepted the credential (2xx).
    Accepted,
    /// Endpoint explicitly rejected the credential or blocked this API for the
    /// key (e.g. `401 ACCESS_TOKEN_TYPE_UNSUPPORTED`, `API_KEY_INVALID`, or
    /// `403 API_KEY_SERVICE_BLOCKED` / `SERVICE_DISABLED`).
    AuthRejected,
    /// Transient error (429, 5xx, timeout, transport) or model-specific error
    /// across all candidates. Never proves that a key belongs to Vertex Express.
    Inconclusive,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum OAuthEndpoint {
    GenerativeLanguage,
    VertexProject(String),
}

static KEY_ENDPOINTS: Mutex<Option<HashMap<[u8; 32], ApiKeyEndpoint>>> = Mutex::const_new(None);
static OAUTH_ENDPOINTS: Mutex<Option<HashMap<[u8; 32], OAuthEndpoint>>> = Mutex::const_new(None);

/// Clears cached `gcp.gemini` endpoint resolution (both `AQ.` API keys and OAuth)
/// so credential changes or explicit live capability refreshes re-probe cleanly.
pub(super) async fn clear_endpoint_cache() {
    if let Some(map) = KEY_ENDPOINTS.lock().await.as_mut() {
        map.clear();
    }
    if let Some(map) = OAUTH_ENDPOINTS.lock().await.as_mut() {
        map.clear();
    }
}

fn key_fingerprint(key: &str) -> [u8; 32] {
    let hash = digest(&SHA256, key.as_bytes());
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(hash.as_ref());
    bytes
}

async fn cached_endpoint(key: &str) -> Option<ApiKeyEndpoint> {
    let fingerprint = key_fingerprint(key);
    KEY_ENDPOINTS
        .lock()
        .await
        .as_ref()
        .and_then(|map| map.get(&fingerprint).copied())
}

async fn cache_endpoint(key: &str, endpoint: ApiKeyEndpoint) {
    let fingerprint = key_fingerprint(key);
    KEY_ENDPOINTS
        .lock()
        .await
        .get_or_insert_with(HashMap::new)
        .insert(fingerprint, endpoint);
}

async fn cached_oauth_endpoint(identity: &OAuthIdentity) -> Option<OAuthEndpoint> {
    let fingerprint = identity.fingerprint();
    OAUTH_ENDPOINTS
        .lock()
        .await
        .as_ref()
        .and_then(|map| map.get(&fingerprint).cloned())
}

async fn cache_oauth_endpoint(identity: &OAuthIdentity, endpoint: OAuthEndpoint) {
    let fingerprint = identity.fingerprint();
    OAUTH_ENDPOINTS
        .lock()
        .await
        .get_or_insert_with(HashMap::new)
        .insert(fingerprint, endpoint);
}

fn oauth_identity(credential: &GoogleCredential) -> Option<OAuthIdentity> {
    match credential {
        GoogleCredential::ApiKey(_) => None,
        GoogleCredential::ServiceAccount(sa) => Some(OAuthIdentity::ServiceAccount(sa.clone())),
        GoogleCredential::AuthorizedUser(user) => Some(OAuthIdentity::AuthorizedUser(user.clone())),
    }
}

async fn candidate_vertex_projects(
    identity: &OAuthIdentity,
    endpoint: Option<&Endpoint>,
    probe_external: bool,
) -> Vec<String> {
    let mut projects = Vec::new();
    let mut push = |candidate: Option<&str>| {
        if let Some(project) = candidate.map(str::trim).filter(|p| !p.is_empty())
            && !projects.iter().any(|existing: &String| existing == project)
        {
            projects.push(project.to_owned());
        }
    };
    push(endpoint.and_then(|ep| ep.project.as_deref()));
    push(identity.embedded_project());
    if let Ok(providers) = koharu_config::get::<Providers>() {
        push(
            providers
                .0
                .get(vertex::PROVIDER_NAME)
                .and_then(|ep| ep.project.as_deref()),
        );
    }
    if probe_external {
        if let Some(default_project) = gcloud_default_project().await {
            push(Some(default_project.as_str()));
        }
        for project in list_accessible_projects(identity).await {
            push(Some(project.as_str()));
        }
    }
    projects
}

async fn resolve_vertex_oauth_project(
    identity: &OAuthIdentity,
    endpoint: Option<&Endpoint>,
    vertex_host: &str,
) -> Option<String> {
    if let Some(OAuthEndpoint::VertexProject(project)) = cached_oauth_endpoint(identity).await {
        return Some(project);
    }
    let probe_external = vertex_host == VERTEX_EXPRESS_HOST;
    let candidates = candidate_vertex_projects(identity, endpoint, probe_external).await;
    for project in candidates {
        let http = Http::signed_in(Bearer::new(identity.clone(), Some(project.clone())));
        let models_base = format!(
            "{vertex_host}/v1/projects/{project}/locations/global/publishers/google/models"
        );
        if probe_count_tokens(&http, None, &models_base).await {
            cache_oauth_endpoint(identity, OAuthEndpoint::VertexProject(project.clone())).await;
            return Some(project);
        }
    }
    None
}

fn base_url_of(endpoint: Option<&Endpoint>) -> Option<String> {
    endpoint
        .and_then(|endpoint| endpoint.base_url.as_ref())
        .map(|url| url.as_str().trim_end_matches('/').to_owned())
}

fn transport_for(
    credential: GoogleCredential,
    endpoint: Option<&Endpoint>,
) -> (Option<String>, Http) {
    match credential {
        GoogleCredential::ApiKey(key) => (Some(key), Http::default()),
        GoogleCredential::ServiceAccount(sa) => (
            None,
            Http::signed_in(Bearer::new(OAuthIdentity::ServiceAccount(sa), None).strip_api_key()),
        ),
        GoogleCredential::AuthorizedUser(user) => {
            let quota_project = endpoint
                .and_then(|endpoint| endpoint.project.clone())
                .or_else(|| user.quota_project_id.clone());
            (
                None,
                Http::signed_in(
                    Bearer::new(OAuthIdentity::AuthorizedUser(user), quota_project).strip_api_key(),
                ),
            )
        }
    }
}

/// Target endpoint resolved for `gcp.gemini` (which may route `AQ.` keys or
/// `cloud-platform` OAuth sign-ins through Vertex AI).
pub(super) enum ResolvedGeminiTarget {
    VertexExpress {
        host: String,
        api_key: String,
    },
    VertexOAuth {
        host: String,
        project: String,
        http: Http,
    },
    GenerativeLanguage {
        base_url: String,
        api_key: Option<String>,
        http: Http,
    },
}

/// Resolves the live endpoint and credentials for `gcp.gemini` (reusing the
/// cached Vertex Express / Vertex OAuth auto-detection), prioritizing
/// `preferred_model` when probing an `AQ.` authorization key against the
/// Gemini Developer API vs Vertex AI Express Mode.
pub(super) async fn resolve_target_for_model(
    endpoint: Option<&Endpoint>,
    preferred_model: Option<&str>,
) -> Result<Option<ResolvedGeminiTarget>> {
    let Some(credential) = load_credential(PROVIDER_NAME).await? else {
        return Ok(None);
    };
    let base_url = base_url_of(endpoint);
    if base_url.is_none()
        && let GoogleCredential::ApiKey(key) = &credential
        && key.starts_with("AQ.")
        && resolve_aq_endpoint(key, BASE_URL, VERTEX_EXPRESS_HOST, preferred_model).await
            == ApiKeyEndpoint::VertexExpress
    {
        return Ok(Some(ResolvedGeminiTarget::VertexExpress {
            host: VERTEX_EXPRESS_HOST.to_owned(),
            api_key: key.clone(),
        }));
    }
    if base_url.is_none()
        && let Some(identity) = oauth_identity(&credential)
    {
        match cached_oauth_endpoint(&identity).await {
            Some(OAuthEndpoint::VertexProject(project)) => {
                let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
                return Ok(Some(ResolvedGeminiTarget::VertexOAuth {
                    host: VERTEX_EXPRESS_HOST.to_owned(),
                    project,
                    http,
                }));
            }
            Some(OAuthEndpoint::GenerativeLanguage) => {}
            None => {
                let (_, gl_http) = transport_for(credential.clone(), endpoint);
                if probe_count_tokens(&gl_http, None, &format!("{BASE_URL}/v1beta/models")).await {
                    cache_oauth_endpoint(&identity, OAuthEndpoint::GenerativeLanguage).await;
                } else if let Some(project) =
                    resolve_vertex_oauth_project(&identity, endpoint, VERTEX_EXPRESS_HOST).await
                {
                    let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
                    return Ok(Some(ResolvedGeminiTarget::VertexOAuth {
                        host: VERTEX_EXPRESS_HOST.to_owned(),
                        project,
                        http,
                    }));
                }
            }
        }
    }
    let (api_key, http) = transport_for(credential, endpoint);
    Ok(Some(ResolvedGeminiTarget::GenerativeLanguage {
        base_url: base_url.unwrap_or_else(|| BASE_URL.to_owned()),
        api_key,
        http,
    }))
}

/// Connects to Google Gemini model `id` using the stored API key, service
/// account, or Google sign-in.
pub(super) async fn connect(id: &str, endpoint: Option<&Endpoint>) -> Result<DynModel<Completion>> {
    let credential = load_credential(PROVIDER_NAME)
        .await?
        .with_context(|| format!("{PROVIDER_NAME} has no API key or sign-in"))?;
    connect_with(id, credential, endpoint, VERTEX_EXPRESS_HOST).await
}

async fn connect_with(
    id: &str,
    credential: GoogleCredential,
    endpoint: Option<&Endpoint>,
    vertex_host: &str,
) -> Result<DynModel<Completion>> {
    connect_with_bases(id, credential, endpoint, BASE_URL, vertex_host).await
}

async fn connect_with_bases(
    id: &str,
    credential: GoogleCredential,
    endpoint: Option<&Endpoint>,
    gl_base: &str,
    vertex_host: &str,
) -> Result<DynModel<Completion>> {
    let filed = catalog_id(PROVIDER_NAME)?;
    let base_url = base_url_of(endpoint);
    if base_url.is_none()
        && let GoogleCredential::ApiKey(key) = &credential
        && key.starts_with("AQ.")
        && resolve_aq_endpoint(key, gl_base, vertex_host, Some(id)).await
            == ApiKeyEndpoint::VertexExpress
    {
        return Ok(vertex::connect_express_gemini(
            id,
            key.clone(),
            filed,
            Some(vertex_host),
        ));
    }
    if base_url.is_none()
        && let Some(identity) = oauth_identity(&credential)
    {
        match cached_oauth_endpoint(&identity).await {
            Some(OAuthEndpoint::VertexProject(project)) => {
                return Ok(vertex::connect_oauth_gemini(
                    id,
                    identity,
                    project,
                    filed,
                    Some(vertex_host),
                ));
            }
            Some(OAuthEndpoint::GenerativeLanguage) => {}
            None => {
                let (_, gl_http) = transport_for(credential.clone(), endpoint);
                if probe_count_tokens(&gl_http, None, &format!("{gl_base}/v1beta/models")).await {
                    cache_oauth_endpoint(&identity, OAuthEndpoint::GenerativeLanguage).await;
                } else if let Some(project) =
                    resolve_vertex_oauth_project(&identity, endpoint, vertex_host).await
                {
                    return Ok(vertex::connect_oauth_gemini(
                        id,
                        identity,
                        project,
                        filed,
                        Some(vertex_host),
                    ));
                }
            }
        }
    }
    let (api_key, http) = transport_for(credential, endpoint);
    let spec = spec(filed, id);
    Ok(model(
        config(spec.provider, api_key.unwrap_or_default(), base_url)?,
        spec,
        DynHttpClient::new(http),
    ))
}

async fn resolve_aq_endpoint(
    key: &str,
    gl_base: &str,
    vertex_host: &str,
    preferred_model: Option<&str>,
) -> ApiKeyEndpoint {
    if let Some(found) = cached_endpoint(key).await {
        return found;
    }
    let http = Http::default();
    // Google AI Studio issues `AQ.` Authorization keys by default (May 2026+),
    // sharing the same prefix as Vertex AI Express Mode keys. Check the
    // model-agnostic `/v1beta/models` endpoint first, then `:countTokens` on
    // `generativelanguage.googleapis.com`. Only fall back to Vertex AI Express
    // Mode when Generative Language *explicitly* rejects the key itself — never
    // on transient 429/5xx/network errors or single-model unavailability.
    let gl_list = probe_generative_language_list(&http, Some(key), gl_base).await;
    if gl_list == ProbeOutcome::Accepted {
        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
        return ApiKeyEndpoint::GenerativeLanguage;
    }
    let gl_count = probe_count_tokens_detailed(
        &http,
        Some(key),
        &format!("{gl_base}/v1beta/models"),
        preferred_model,
    )
    .await;
    if gl_count == ProbeOutcome::Accepted {
        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
        return ApiKeyEndpoint::GenerativeLanguage;
    }
    if gl_count == ProbeOutcome::AuthRejected
        && probe_count_tokens_detailed(
            &http,
            Some(key),
            &format!("{vertex_host}/v1/publishers/google/models"),
            preferred_model,
        )
        .await
            == ProbeOutcome::Accepted
    {
        cache_endpoint(key, ApiKeyEndpoint::VertexExpress).await;
        return ApiKeyEndpoint::VertexExpress;
    }
    ApiKeyEndpoint::GenerativeLanguage
}

/// Lists Google Gemini models for the configured credential, or none while
/// unconfigured.
pub(super) async fn models(
    endpoint: Option<&Endpoint>,
    live_catalog: &Catalog,
) -> Result<Vec<Model>> {
    let Some(credential) = load_credential(PROVIDER_NAME).await? else {
        return Ok(Vec::new());
    };
    models_with(
        credential,
        endpoint,
        BASE_URL,
        VERTEX_EXPRESS_HOST,
        live_catalog,
    )
    .await
}

/// Inspects a single Gemini model live via `GET /v1beta/models/{id}` (or
/// delegates to Vertex AI using `gcp.gemini`'s own resolved credential when it
/// genuinely routes through Vertex).
pub(super) async fn inspect_model(
    id: &str,
    endpoint: Option<&Endpoint>,
    live_catalog: &Catalog,
) -> Result<Option<Model>> {
    let filed = catalog_id(PROVIDER_NAME)?;
    clear_endpoint_cache().await;
    let Some(target) = resolve_target_for_model(endpoint, Some(id)).await? else {
        return Ok(catalog::lookup_spec(live_catalog, filed, id).map(|s| Model::from(&s)));
    };
    match target {
        ResolvedGeminiTarget::VertexExpress { host, api_key } => {
            let mut m = vertex::inspect_gemini_model_with(
                &Http::default(),
                Some(api_key.as_str()),
                &host,
                id,
                live_catalog,
            )
            .await;
            m.vendor = PROVIDER_NAME.to_owned();
            m.reference = format!("{PROVIDER_NAME}/{id}");
            Ok(Some(m))
        }
        ResolvedGeminiTarget::VertexOAuth { host, http, .. } => {
            let mut m =
                vertex::inspect_gemini_model_with(&http, None, &host, id, live_catalog).await;
            m.vendor = PROVIDER_NAME.to_owned();
            m.reference = format!("{PROVIDER_NAME}/{id}");
            Ok(Some(m))
        }
        ResolvedGeminiTarget::GenerativeLanguage {
            base_url,
            api_key,
            http,
        } => {
            let root = base_url.trim_end_matches('/');
            let uri = format!("{root}/v1beta/models/{id}");
            let mut builder = http::Request::get(&uri);
            if let Some(key) = api_key.as_deref() {
                builder = builder.header("x-goog-api-key", key);
            }
            if let Ok(request) = builder.body(RequestBody::Bytes(bytes::Bytes::new()))
                && let Ok(response) = http.send(request).await
                && let Ok(response) = http_client::reject_non_success(response).await
            {
                let mut body = Vec::new();
                let mut stream = response.into_body();
                while let Ok(Some(chunk)) = stream.try_next().await {
                    body.extend_from_slice(&chunk);
                }
                if let Ok(value) = serde_json::from_slice::<Value>(&body)
                    && let Some(listed) = parse_model_object(&value)
                    && let Some(model) = model_from_listed(filed, listed, live_catalog)
                {
                    return Ok(Some(model));
                }
            }
            Ok(catalog::lookup_spec(live_catalog, filed, id).map(|s| Model::from(&s)))
        }
    }
}

async fn try_vertex_express(
    http: &Http,
    api_key: Option<&str>,
    custom_base: Option<&str>,
    vertex_host: &str,
    filed: ProviderId,
    live_catalog: &Catalog,
) -> Option<Vec<Model>> {
    if custom_base.is_some() {
        return None;
    }
    let key = api_key?;
    if !probe_count_tokens(
        http,
        Some(key),
        &format!("{vertex_host}/v1/publishers/google/models"),
    )
    .await
    {
        return None;
    }
    cache_endpoint(key, ApiKeyEndpoint::VertexExpress).await;
    Some(vertex::express_gemini_models(filed, live_catalog))
}

async fn try_vertex_oauth(
    identity: Option<&OAuthIdentity>,
    endpoint: Option<&Endpoint>,
    custom_base: Option<&str>,
    vertex_host: &str,
    filed: ProviderId,
    live_catalog: &Catalog,
) -> Option<Vec<Model>> {
    if custom_base.is_some() {
        return None;
    }
    let identity = identity?;
    let _project = resolve_vertex_oauth_project(identity, endpoint, vertex_host).await?;
    Some(vertex::express_gemini_models(filed, live_catalog))
}

async fn models_with(
    credential: GoogleCredential,
    endpoint: Option<&Endpoint>,
    default_base: &str,
    vertex_host: &str,
    live_catalog: &Catalog,
) -> Result<Vec<Model>> {
    let filed = catalog_id(PROVIDER_NAME)?;
    let custom_base = base_url_of(endpoint);
    let root = custom_base
        .as_deref()
        .unwrap_or(default_base)
        .trim_end_matches('/');
    let identity = oauth_identity(&credential);
    let (api_key, http) = transport_for(credential, endpoint);

    match list_generative_language_models(&http, api_key.as_deref(), root).await {
        Ok(listed) => {
            let models = models_from_listed(filed, listed, live_catalog);
            if !models.is_empty() {
                if custom_base.is_none() {
                    if let Some(key) = api_key.as_deref() {
                        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                    } else if let Some(identity) = identity.as_ref() {
                        cache_oauth_endpoint(identity, OAuthEndpoint::GenerativeLanguage).await;
                    }
                }
                return Ok(models);
            }
            if probe_count_tokens(&http, api_key.as_deref(), &format!("{root}/v1beta/models")).await
            {
                tracing::warn!(
                    "Gemini /v1beta/models returned no usable models; using live catalog after verifying credential"
                );
                if custom_base.is_none() {
                    if let Some(key) = api_key.as_deref() {
                        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                    } else if let Some(identity) = identity.as_ref() {
                        cache_oauth_endpoint(identity, OAuthEndpoint::GenerativeLanguage).await;
                    }
                }
                return Ok(catalog_models(filed, live_catalog));
            }
            bail!("Gemini /v1beta/models returned no usable models")
        }
        Err(ListError::UnsupportedTokenType(error)) => {
            match probe_count_tokens_detailed(
                &http,
                api_key.as_deref(),
                &format!("{root}/v1beta/models"),
                None,
            )
            .await
            {
                ProbeOutcome::Accepted => {
                    tracing::warn!(
                        "Gemini /v1beta/models rejected token type ({error:#}), but :countTokens succeeded on Generative Language; keeping Gemini Developer API"
                    );
                    if custom_base.is_none()
                        && let Some(key) = api_key.as_deref()
                    {
                        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                    }
                    return Ok(catalog_models(filed, live_catalog));
                }
                ProbeOutcome::AuthRejected => {
                    if let Some(models) = try_vertex_express(
                        &http,
                        api_key.as_deref(),
                        custom_base.as_deref(),
                        vertex_host,
                        filed,
                        live_catalog,
                    )
                    .await
                    {
                        return Ok(models);
                    }
                }
                ProbeOutcome::Inconclusive => {}
            }
            Err(error)
        }
        Err(ListError::InvalidApiKey(error)) => Err(error),
        Err(ListError::FallbackEligible(error)) => {
            match probe_count_tokens_detailed(
                &http,
                api_key.as_deref(),
                &format!("{root}/v1beta/models"),
                None,
            )
            .await
            {
                ProbeOutcome::Accepted => {
                    tracing::warn!(
                        "Gemini /v1beta/models failed ({error:#}); using live catalog after verifying credential"
                    );
                    if custom_base.is_none() {
                        if let Some(key) = api_key.as_deref() {
                            cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                        } else if let Some(identity) = identity.as_ref() {
                            cache_oauth_endpoint(identity, OAuthEndpoint::GenerativeLanguage).await;
                        }
                    }
                    return Ok(catalog_models(filed, live_catalog));
                }
                ProbeOutcome::AuthRejected => {
                    if api_key.as_deref().is_some_and(|key| key.starts_with("AQ."))
                        && let Some(models) = try_vertex_express(
                            &http,
                            api_key.as_deref(),
                            custom_base.as_deref(),
                            vertex_host,
                            filed,
                            live_catalog,
                        )
                        .await
                    {
                        return Ok(models);
                    }
                }
                ProbeOutcome::Inconclusive => {}
            }
            if let Some(models) = try_vertex_oauth(
                identity.as_ref(),
                endpoint,
                custom_base.as_deref(),
                vertex_host,
                filed,
                live_catalog,
            )
            .await
            {
                return Ok(models);
            }
            Err(error)
        }
        Err(ListError::Fatal(error)) => {
            if api_key.as_deref().is_some_and(|key| key.starts_with("AQ.")) {
                match probe_count_tokens_detailed(
                    &http,
                    api_key.as_deref(),
                    &format!("{root}/v1beta/models"),
                    None,
                )
                .await
                {
                    ProbeOutcome::Accepted => {
                        if custom_base.is_none()
                            && let Some(key) = api_key.as_deref()
                        {
                            cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                        }
                        return Ok(catalog_models(filed, live_catalog));
                    }
                    ProbeOutcome::AuthRejected => {
                        if let Some(models) = try_vertex_express(
                            &http,
                            api_key.as_deref(),
                            custom_base.as_deref(),
                            vertex_host,
                            filed,
                            live_catalog,
                        )
                        .await
                        {
                            return Ok(models);
                        }
                    }
                    ProbeOutcome::Inconclusive => {}
                }
            }
            if let Some(models) = try_vertex_oauth(
                identity.as_ref(),
                endpoint,
                custom_base.as_deref(),
                vertex_host,
                filed,
                live_catalog,
            )
            .await
            {
                return Ok(models);
            }
            Err(error)
        }
    }
}

struct ListedModel {
    id: String,
    display_name: Option<String>,
    input_token_limit: Option<u32>,
    output_token_limit: Option<u32>,
    temperature: Option<f64>,
    max_temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    thinking: Option<bool>,
}

enum ListError {
    /// HTTP 401 `ACCESS_TOKEN_TYPE_UNSUPPORTED` (Vertex AI Express Mode `AQ.` key
    /// sent to `generativelanguage.googleapis.com`).
    UnsupportedTokenType(anyhow::Error),
    /// Explicit `API_KEY_INVALID` rejection: fail closed without probing.
    InvalidApiKey(anyhow::Error),
    /// Restricted/unsupported `ListModels` or unreadable payload: verify with
    /// `:countTokens` before falling back to the built-in catalog.
    FallbackEligible(anyhow::Error),
    /// Transport or authentication failure: fail closed.
    Fatal(anyhow::Error),
}

async fn list_generative_language_models(
    http: &Http,
    api_key: Option<&str>,
    root: &str,
) -> std::result::Result<Vec<ListedModel>, ListError> {
    let mut models = Vec::new();
    let mut page_token: Option<String> = None;

    for _ in 0..MAX_PAGES {
        let mut url = url::Url::parse(&format!("{root}/v1beta/models"))
            .map_err(|error| ListError::Fatal(error.into()))?;
        {
            let mut query = url.query_pairs_mut();
            query.append_pair("pageSize", "1000");
            if let Some(token) = page_token.as_deref() {
                query.append_pair("pageToken", token);
            }
        }
        let mut builder = http::Request::get(url.as_str());
        if let Some(key) = api_key {
            builder = builder.header("x-goog-api-key", key);
        }
        let request = builder
            .body(RequestBody::Bytes(bytes::Bytes::new()))
            .map_err(|error| ListError::Fatal(error.into()))?;
        let response = http.send(request).await.map_err(classify_http_error)?;
        let response = http_client::reject_non_success(response)
            .await
            .map_err(classify_http_error)?;
        let mut body = Vec::new();
        let mut stream = response.into_body();
        while let Some(chunk) = stream
            .try_next()
            .await
            .map_err(|error| ListError::FallbackEligible(anyhow!(error)))?
        {
            body.extend_from_slice(&chunk);
        }
        let (page_models, next) = parse_models_page(&body).map_err(ListError::FallbackEligible)?;
        models.extend(page_models);
        let Some(next) = next else { break };
        if page_token.as_deref() == Some(next.as_str()) {
            break;
        }
        page_token = Some(next);
    }
    Ok(models)
}

fn classify_http_error(error: http_client::Error) -> ListError {
    match &error {
        http_client::Error::InvalidStatusCodeWithDetails { status, body, .. } => {
            if *status == StatusCode::UNAUTHORIZED && body.contains("ACCESS_TOKEN_TYPE_UNSUPPORTED")
            {
                ListError::UnsupportedTokenType(anyhow!(error))
            } else if body.contains("API_KEY_INVALID") {
                ListError::InvalidApiKey(anyhow!(error))
            } else if matches!(
                *status,
                StatusCode::FORBIDDEN | StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
            ) {
                ListError::FallbackEligible(anyhow!(error))
            } else {
                ListError::Fatal(anyhow!(error))
            }
        }
        _ => ListError::Fatal(anyhow!(error)),
    }
}

fn parse_model_object(value: &Value) -> Option<ListedModel> {
    let entry = value.as_object()?;
    if let Some(methods) = entry
        .get("supportedGenerationMethods")
        .and_then(Value::as_array)
        && !methods
            .iter()
            .any(|method| method.as_str() == Some("generateContent"))
    {
        return None;
    }
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .map(|name| name.strip_prefix("models/").unwrap_or(name))
        .filter(|name| !name.is_empty());
    let base_id = entry
        .get("baseModelId")
        .and_then(Value::as_str)
        .map(str::trim)
        .map(|id| id.strip_prefix("models/").unwrap_or(id))
        .filter(|id| !id.is_empty());
    let id = name.or(base_id)?;
    let display_name = entry
        .get("displayName")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned);
    let input_token_limit = entry
        .get("inputTokenLimit")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let output_token_limit = entry
        .get("outputTokenLimit")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let temperature = entry.get("temperature").and_then(Value::as_f64);
    let max_temperature = entry.get("maxTemperature").and_then(Value::as_f64);
    let top_p = entry.get("topP").and_then(Value::as_f64);
    let top_k = entry
        .get("topK")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let thinking = entry.get("thinking").and_then(Value::as_bool);
    Some(ListedModel {
        id: id.to_owned(),
        display_name,
        input_token_limit,
        output_token_limit,
        temperature,
        max_temperature,
        top_p,
        top_k,
        thinking,
    })
}

/// Decodes one page of `GET /v1beta/models`. Prefers `name` (the callable model
/// resource id without `models/`) over `baseModelId`, skips malformed entries
/// instead of failing the page, and skips entries whose
/// `supportedGenerationMethods` exclude `generateContent`.
fn parse_models_page(body: &[u8]) -> Result<(Vec<ListedModel>, Option<String>)> {
    let page: Value =
        serde_json::from_slice(body).context("Gemini model list is not valid JSON")?;
    let Some(object) = page.as_object() else {
        bail!("Gemini model list is not a JSON object");
    };
    let entries = match object.get("models") {
        Some(Value::Array(entries)) => entries.as_slice(),
        Some(_) => bail!("Gemini model list `models` is not an array"),
        None => &[],
    };
    let mut models = Vec::with_capacity(entries.len());
    for entry in entries {
        if let Some(parsed) = parse_model_object(entry) {
            models.push(parsed);
        }
    }
    let next = object
        .get("nextPageToken")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(str::to_owned);
    Ok((models, next))
}

fn model_from_listed(
    vendor: ProviderId,
    listed: ListedModel,
    live_catalog: &Catalog,
) -> Option<Model> {
    let found = catalog::lookup_spec(live_catalog, vendor, &listed.id);
    if found
        .as_ref()
        .is_some_and(|spec| !spec.tools && !spec.structured_output)
    {
        return None;
    }
    if found
        .as_ref()
        .is_some_and(|spec| spec.details.output.is_some_and(|output| output.image))
    {
        return None;
    }
    let spec = found.unwrap_or_else(|| {
        let name = listed
            .display_name
            .clone()
            .unwrap_or_else(|| listed.id.clone());
        unlisted(vendor, &listed.id).with_display_name(name)
    });
    let mut model = Model::from(&spec);
    model.metadata_source = "live".to_owned();
    if let Some(limit) = listed.input_token_limit {
        model.context_window = Some(limit);
    }
    if let Some(limit) = listed.output_token_limit {
        model.max_output_tokens = Some(limit);
    }
    if model.sampling.mode != "never" {
        if let Some(max_temp) = listed.max_temperature {
            model.sampling.max_temperature = Some(max_temp);
        }
        if let Some(temp) = listed.temperature {
            model.sampling.default_temperature = Some(temp);
        }
        if let Some(top_p) = listed.top_p {
            model.sampling.default_top_p = Some(top_p);
        }
        if let Some(top_k) = listed.top_k {
            model.sampling.default_top_k = Some(top_k);
        }
    }
    if let Some(thinking) = listed.thinking {
        if !thinking {
            model.reasoning = false;
            model.reasoning_levels.clear();
            model.reasoning_default = None;
            model.reasoning_source = "live".to_owned();
        } else if !model.reasoning {
            model.reasoning = true;
            if model.reasoning_levels.is_empty() {
                model.reasoning_source = "unknown".to_owned();
            }
        }
    }
    Some(model)
}

fn models_from_listed(
    vendor: ProviderId,
    listed: Vec<ListedModel>,
    live_catalog: &Catalog,
) -> Vec<Model> {
    let mut seen = HashSet::new();
    listed
        .into_iter()
        .filter(|model| seen.insert(model.id.clone()))
        .filter_map(|model| model_from_listed(vendor, model, live_catalog))
        .collect()
}

fn catalog_models(vendor: ProviderId, live_catalog: &Catalog) -> Vec<Model> {
    let mut listed: Vec<ModelSpec> = live_catalog
        .iter()
        .filter(|spec| spec.provider.vendor() == vendor.vendor())
        .filter(|spec| {
            !spec.details.output.is_some_and(|output| output.image)
                && (spec.tools || spec.structured_output)
        })
        .cloned()
        .collect();
    listed.sort_by(|left, right| left.id.cmp(&right.id));
    listed.iter().map(Model::from).collect()
}

fn is_definitive_auth_rejection(status: StatusCode, body: &str) -> bool {
    if status == StatusCode::UNAUTHORIZED {
        return true;
    }
    if status == StatusCode::BAD_REQUEST {
        return body.contains("API_KEY_INVALID");
    }
    if status == StatusCode::FORBIDDEN {
        return body.contains("API_KEY_SERVICE_BLOCKED")
            || body.contains("SERVICE_DISABLED")
            || body.contains("ACCESS_TOKEN_SCOPE_INSUFFICIENT");
    }
    false
}

/// Lightweight model-agnostic probe against `GET {gl_base}/v1beta/models?pageSize=1`.
async fn probe_generative_language_list(
    http: &Http,
    api_key: Option<&str>,
    gl_base: &str,
) -> ProbeOutcome {
    let Ok(client) = reqwest() else {
        return ProbeOutcome::Inconclusive;
    };
    let uri = format!("{}/v1beta/models?pageSize=1", gl_base.trim_end_matches('/'));
    let mut builder = http::Request::get(uri);
    if let Some(key) = api_key {
        builder = builder.header("x-goog-api-key", key);
    }
    let Ok((parts, ())) = builder.body(()).map(http::Request::into_parts) else {
        return ProbeOutcome::Inconclusive;
    };
    let Ok(parts) = http.authorized(parts).await else {
        return ProbeOutcome::Inconclusive;
    };
    let Ok(response) = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .timeout(PROBE_TIMEOUT)
        .send()
        .await
    else {
        return ProbeOutcome::Inconclusive;
    };
    let status = response.status();
    if status.is_success() {
        return ProbeOutcome::Accepted;
    }
    let body = response.text().await.unwrap_or_default();
    if is_definitive_auth_rejection(status, &body) {
        ProbeOutcome::AuthRejected
    } else {
        ProbeOutcome::Inconclusive
    }
}

/// Verifies that the credential is accepted on `models_base` via a free
/// `:countTokens` request, failing closed on any auth or transport error.
async fn probe_count_tokens(http: &Http, api_key: Option<&str>, models_base: &str) -> bool {
    probe_count_tokens_detailed(http, api_key, models_base, None).await == ProbeOutcome::Accepted
}

async fn probe_count_tokens_detailed(
    http: &Http,
    api_key: Option<&str>,
    models_base: &str,
    preferred_model: Option<&str>,
) -> ProbeOutcome {
    let Ok(client) = reqwest() else {
        return ProbeOutcome::Inconclusive;
    };
    let models_base = models_base.trim_end_matches('/');
    let mut candidates: Vec<&str> = Vec::with_capacity(PROBE_MODELS.len() + 1);
    if let Some(model) = preferred_model.map(str::trim).filter(|m| !m.is_empty()) {
        candidates.push(model);
    }
    for &probe_model in PROBE_MODELS {
        if !candidates.contains(&probe_model) {
            candidates.push(probe_model);
        }
    }

    for probe_model in candidates {
        let uri = format!("{models_base}/{probe_model}:countTokens");
        let mut builder = http::Request::post(uri).header(CONTENT_TYPE, "application/json");
        if let Some(key) = api_key {
            builder = builder.header("x-goog-api-key", key);
        }
        let Ok((parts, ())) = builder.body(()).map(http::Request::into_parts) else {
            return ProbeOutcome::Inconclusive;
        };
        let Ok(parts) = http.authorized(parts).await else {
            return ProbeOutcome::Inconclusive;
        };
        let response = client
            .request(parts.method, parts.uri.to_string())
            .headers(parts.headers)
            .body(PROBE_BODY)
            .timeout(PROBE_TIMEOUT)
            .send()
            .await;
        match response {
            Ok(response) if response.status().is_success() => return ProbeOutcome::Accepted,
            Ok(response) => {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                if is_definitive_auth_rejection(status, &body) {
                    return ProbeOutcome::AuthRejected;
                }
                // Model-specific 404/400/403 or transient 429/5xx: try the next probe model.
                continue;
            }
            Err(_) => {
                break;
            }
        }
    }
    ProbeOutcome::Inconclusive
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpListener,
    };

    use super::*;

    async fn spawn_server(
        handler: impl Fn(String, String) -> (u16, String) + Send + Sync + 'static,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    let raw = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = raw.lines();
                    let first = lines.next().unwrap_or_default();
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or_default().to_owned();
                    let path = parts.next().unwrap_or_default().to_owned();
                    let (status, body) = handler(method, path);
                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        401 => "Unauthorized",
                        403 => "Forbidden",
                        404 => "Not Found",
                        _ => "Error",
                    };
                    let reply = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes()).await;
                });
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn parses_live_models_leniently_and_filters_non_generate_content_and_duplicates() {
        let body = json!({
            "models": [
                {
                    "name": "models/gemini-2.5-flash",
                    "displayName": "Gemini 2.5 Flash",
                    "supportedGenerationMethods": ["generateContent", "countTokens"]
                },
                {
                    "name": "models/gemini-2.5-flash",
                    "displayName": "Gemini 2.5 Flash Duplicate",
                    "supportedGenerationMethods": ["generateContent"]
                },
                {
                    "name": "models/gemini-2.5-flash-20250601",
                    "baseModelId": "gemini-2.5-flash",
                    "displayName": "Gemini 2.5 Flash Snapshot",
                    "supportedGenerationMethods": ["generateContent"]
                },
                {
                    "name": "models/text-embedding-004",
                    "displayName": "Text Embedding",
                    "supportedGenerationMethods": ["embedContent"]
                },
                {
                    "name": "models/imagen-3.0-generate-002",
                    "displayName": "Imagen 3",
                    "supportedGenerationMethods": ["predict"]
                },
                {
                    "name": "models/gemini-next-gen",
                    "displayName": "Gemini Next Gen",
                    "supportedGenerationMethods": ["generateContent"]
                },
                {}
            ],
            "nextPageToken": "page-2"
        });
        let (listed, next) = parse_models_page(body.to_string().as_bytes()).unwrap();
        assert_eq!(next.as_deref(), Some("page-2"));
        let vendor = catalog_id(PROVIDER_NAME).unwrap();
        let models = models_from_listed(vendor, listed, Catalog::builtin());
        let refs: Vec<&str> = models
            .iter()
            .map(|model| model.reference.as_str())
            .collect();
        assert_eq!(
            refs,
            vec![
                "gcp.gemini/gemini-2.5-flash",
                "gcp.gemini/gemini-2.5-flash-20250601",
                "gcp.gemini/gemini-next-gen",
            ]
        );
        assert!(models.iter().all(|model| model.vendor == PROVIDER_NAME));
        assert!(models.iter().all(|model| model.metadata_source == "live"));
    }

    #[test]
    fn parses_live_gemini_limits_sampling_defaults_and_thinking() {
        let body = json!({
            "models": [{
                "name": "models/gemini-2.5-flash",
                "displayName": "Gemini 2.5 Flash",
                "inputTokenLimit": 1048576,
                "outputTokenLimit": 65536,
                "temperature": 1.0,
                "maxTemperature": 2.0,
                "topP": 0.95,
                "topK": 64,
                "thinking": true,
                "supportedGenerationMethods": ["generateContent"]
            }]
        });
        let (listed, _) = parse_models_page(body.to_string().as_bytes()).unwrap();
        let vendor = catalog_id(PROVIDER_NAME).unwrap();
        let models = models_from_listed(vendor, listed, Catalog::builtin());
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.context_window, Some(1_048_576));
        assert_eq!(m.max_output_tokens, Some(65_536));
        assert_eq!(m.sampling.default_temperature, Some(1.0));
        assert_eq!(m.sampling.max_temperature, Some(2.0));
        assert_eq!(m.sampling.default_top_p, Some(0.95));
        assert_eq!(m.sampling.default_top_k, Some(64));
        assert!(!m.safety_filters.is_empty());
    }

    #[tokio::test]
    async fn falls_back_to_catalog_when_list_models_is_restricted_but_count_tokens_succeeds() {
        let gl_base = spawn_server(|method, path| {
            if method == "GET" && path.starts_with("/v1beta/models") {
                (
                    403,
                    json!({"error": {"code": 403, "status": "PERMISSION_DENIED"}}).to_string(),
                )
            } else if method == "POST" && path == "/v1beta/models/gemini-2.5-flash:countTokens" {
                (200, json!({"totalTokens": 1}).to_string())
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;
        let vertex_base = spawn_server(|_, _| (401, "{}".to_owned())).await;

        let models = models_with(
            GoogleCredential::ApiKey("AIzaSy-restricted-list-models".to_owned()),
            None,
            &gl_base,
            &vertex_base,
            Catalog::builtin(),
        )
        .await
        .unwrap();
        assert!(
            models
                .iter()
                .any(|m| m.reference == "gcp.gemini/gemini-2.5-flash")
        );
        assert!(models.iter().all(|m| m.vendor == PROVIDER_NAME));
    }

    #[tokio::test]
    async fn fails_closed_when_api_key_is_invalid() {
        let gl_base = spawn_server(|_, _| {
            (
                400,
                json!({
                    "error": {
                        "code": 400,
                        "status": "INVALID_ARGUMENT",
                        "details": [{"reason": "API_KEY_INVALID"}]
                    }
                })
                .to_string(),
            )
        })
        .await;
        let vertex_base = spawn_server(|_, _| (401, "{}".to_owned())).await;

        let result = models_with(
            GoogleCredential::ApiKey("AIzaSy-invalid-key".to_owned()),
            None,
            &gl_base,
            &vertex_base,
            Catalog::builtin(),
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn routes_valid_vertex_express_aq_key_added_under_gemini() {
        let gl_base = spawn_server(|_, _| {
            (
                401,
                json!({
                    "error": {
                        "code": 401,
                        "status": "UNAUTHENTICATED",
                        "details": [{"reason": "ACCESS_TOKEN_TYPE_UNSUPPORTED"}]
                    }
                })
                .to_string(),
            )
        })
        .await;
        let vertex_base = spawn_server(|method, path| {
            if method == "POST"
                && path == "/v1/publishers/google/models/gemini-3.8-flash:countTokens"
            {
                (200, json!({"totalTokens": 1}).to_string())
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;

        let key = "AQ.Ab8RN6-valid-express-key".to_owned();
        let models = models_with(
            GoogleCredential::ApiKey(key.clone()),
            None,
            &gl_base,
            &vertex_base,
            Catalog::builtin(),
        )
        .await
        .unwrap();
        assert!(
            models
                .iter()
                .any(|m| m.reference == "gcp.gemini/gemini-3.8-flash")
        );
        assert!(models.iter().all(|m| m.vendor == PROVIDER_NAME));

        let connected = connect_with_bases(
            "gemini-3.8-flash",
            GoogleCredential::ApiKey(key),
            None,
            &gl_base,
            &vertex_base,
        )
        .await
        .unwrap();
        assert_eq!(connected.spec().unwrap().provider.vendor(), PROVIDER_NAME);
    }

    #[tokio::test]
    async fn follows_pagination_and_falls_back_on_unreadable_listing_body() {
        let paged_base = spawn_server(|method, path| {
            if method == "GET" && path == "/v1beta/models?pageSize=1000" {
                (
                    200,
                    json!({
                        "models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}],
                        "nextPageToken": "p2"
                    })
                    .to_string(),
                )
            } else if method == "GET" && path == "/v1beta/models?pageSize=1000&pageToken=p2" {
                (
                    200,
                    json!({
                        "models": [{"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]}]
                    })
                    .to_string(),
                )
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;
        let vertex_base = spawn_server(|_, _| (401, "{}".to_owned())).await;

        let paged = models_with(
            GoogleCredential::ApiKey("AIzaSy-paged-key".to_owned()),
            None,
            &paged_base,
            &vertex_base,
            Catalog::builtin(),
        )
        .await
        .unwrap();
        let refs: Vec<&str> = paged.iter().map(|m| m.reference.as_str()).collect();
        assert_eq!(
            refs,
            vec!["gcp.gemini/gemini-2.5-flash", "gcp.gemini/gemini-2.5-pro"]
        );

        let broken_body_base = spawn_server(|method, path| {
            if method == "GET" && path.starts_with("/v1beta/models") {
                (200, "not-json".to_owned())
            } else if method == "POST" && path == "/v1beta/models/gemini-2.5-flash:countTokens" {
                (200, json!({"totalTokens": 1}).to_string())
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;

        let fallback = models_with(
            GoogleCredential::ApiKey("AIzaSy-broken-list-body".to_owned()),
            None,
            &broken_body_base,
            &vertex_base,
            Catalog::builtin(),
        )
        .await
        .unwrap();
        assert!(
            fallback
                .iter()
                .any(|m| m.reference == "gcp.gemini/gemini-2.5-flash")
        );
    }

    #[tokio::test]
    async fn fails_closed_for_invalid_aq_key() {
        let gl_base = spawn_server(|_, _| {
            (
                401,
                json!({
                    "error": {
                        "code": 401,
                        "status": "UNAUTHENTICATED",
                        "details": [{"reason": "ACCESS_TOKEN_TYPE_UNSUPPORTED"}]
                    }
                })
                .to_string(),
            )
        })
        .await;
        let vertex_base = spawn_server(|_, _| (401, "{}".to_owned())).await;

        let result = models_with(
            GoogleCredential::ApiKey("AQ.invalid-express-key".to_owned()),
            None,
            &gl_base,
            &vertex_base,
            Catalog::builtin(),
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn routes_cloud_platform_oauth_adc_under_gemini_via_vertex() {
        let token_server = spawn_server(|method, path| {
            if method == "POST" && path == "/token" {
                (
                    200,
                    json!({"access_token": "ya29.test-adc-token", "expires_in": 3600}).to_string(),
                )
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;
        let gl_base = spawn_server(|_, _| {
            (
                403,
                json!({
                    "error": {
                        "code": 403,
                        "status": "PERMISSION_DENIED",
                        "details": [{"reason": "ACCESS_TOKEN_SCOPE_INSUFFICIENT"}]
                    }
                })
                .to_string(),
            )
        })
        .await;
        let vertex_base = spawn_server(|method, path| {
            if method == "POST"
                && path == "/v1/projects/adc-demo/locations/global/publishers/google/models/gemini-3.8-flash:countTokens"
            {
                (200, json!({"totalTokens": 1}).to_string())
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;

        let adc_json = json!({
            "type": "authorized_user",
            "client_id": "test-client-id",
            "client_secret": "test-client-secret",
            "refresh_token": "1//adc-vertex-fallback-token",
            "quota_project_id": "adc-demo",
            "token_uri": format!("{token_server}/token"),
        })
        .to_string();
        let cred = crate::hosted::google_auth::parse_credential(&adc_json).unwrap();

        let models = models_with(
            cred.clone(),
            None,
            &gl_base,
            &vertex_base,
            Catalog::builtin(),
        )
        .await
        .unwrap();
        assert!(!models.is_empty());
        assert!(models.iter().all(|m| m.vendor == PROVIDER_NAME));

        let connected = connect_with_bases("gemini-3.8-flash", cred, None, &gl_base, &vertex_base)
            .await
            .unwrap();
        assert_eq!(connected.spec().unwrap().provider.vendor(), PROVIDER_NAME);
    }

    #[tokio::test]
    async fn keeps_ai_studio_aq_auth_key_on_generative_language_even_if_vertex_also_accepts_it() {
        // Google AI Studio Authorization keys (`AQ.` prefix since May 2026)
        // must resolve to Generative Language (Gemini Developer API) whenever
        // `generativelanguage.googleapis.com` accepts `/v1beta/models` or
        // `:countTokens`, even if `aiplatform.googleapis.com` would also return 200.
        let gl_base = spawn_server(|method, path| {
            if method == "GET" && path.starts_with("/v1beta/models") {
                (
                    200,
                    json!({
                        "models": [{
                            "name": "models/gemini-4-neon",
                            "supportedGenerationMethods": ["generateContent"]
                        }]
                    })
                    .to_string(),
                )
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;
        let vertex_base = spawn_server(|_, _| (200, json!({"totalTokens": 1}).to_string())).await;

        let key = "AQ.ai-studio-auth-key-list-ok";
        let resolved =
            resolve_aq_endpoint(key, &gl_base, &vertex_base, Some("gemini-4-neon")).await;
        assert_eq!(resolved, ApiKeyEndpoint::GenerativeLanguage);
    }

    #[tokio::test]
    async fn keeps_ai_studio_aq_key_on_generative_language_when_first_probe_model_is_forbidden() {
        let gl_base = spawn_server(|method, path| {
            if method == "GET" && path.starts_with("/v1beta/models") {
                (
                    403,
                    json!({"error": {"code": 403, "status": "PERMISSION_DENIED"}}).to_string(),
                )
            } else if method == "POST" && path == "/v1beta/models/gemini-4-neon:countTokens" {
                (200, json!({"totalTokens": 1}).to_string())
            } else {
                (
                    403,
                    json!({"error": {"code": 403, "message": "model not enabled"}}).to_string(),
                )
            }
        })
        .await;
        let vertex_base = spawn_server(|_, _| (200, json!({"totalTokens": 1}).to_string())).await;

        let key = "AQ.ai-studio-auth-key-model-tier-403";
        let resolved =
            resolve_aq_endpoint(key, &gl_base, &vertex_base, Some("gemini-4-neon")).await;
        assert_eq!(resolved, ApiKeyEndpoint::GenerativeLanguage);
    }

    #[tokio::test]
    async fn does_not_misclassify_aq_key_as_vertex_express_on_transient_gl_errors() {
        let gl_base = spawn_server(|_, _| {
            (
                503,
                json!({"error": {"code": 503, "status": "UNAVAILABLE"}}).to_string(),
            )
        })
        .await;
        let vertex_base = spawn_server(|_, _| (200, json!({"totalTokens": 1}).to_string())).await;

        let key = "AQ.ai-studio-auth-key-transient-503";
        let resolved =
            resolve_aq_endpoint(key, &gl_base, &vertex_base, Some("gemini-4-neon")).await;
        assert_eq!(resolved, ApiKeyEndpoint::GenerativeLanguage);
        // Transient inconclusive probes must NOT poison the endpoint cache.
        assert_eq!(cached_endpoint(key).await, None);
    }

    #[tokio::test]
    async fn clear_endpoint_cache_allows_reprobing_after_propagation_delay() {
        let key = "AQ.ai-studio-propagation-reprobe";
        cache_endpoint(key, ApiKeyEndpoint::VertexExpress).await;
        assert_eq!(
            cached_endpoint(key).await,
            Some(ApiKeyEndpoint::VertexExpress)
        );

        clear_endpoint_cache().await;
        assert_eq!(cached_endpoint(key).await, None);

        let gl_base = spawn_server(|method, path| {
            if method == "GET" && path.starts_with("/v1beta/models") {
                (200, json!({"models": []}).to_string())
            } else {
                (404, "{}".to_owned())
            }
        })
        .await;
        let vertex_base = spawn_server(|_, _| (200, json!({"totalTokens": 1}).to_string())).await;

        let resolved =
            resolve_aq_endpoint(key, &gl_base, &vertex_base, Some("gemini-4-neon")).await;
        assert_eq!(resolved, ApiKeyEndpoint::GenerativeLanguage);
    }
}

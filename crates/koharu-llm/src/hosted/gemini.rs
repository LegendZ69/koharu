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
    Endpoint, Http, Providers, catalog_id, config,
    google_auth::{
        Bearer, GoogleCredential, OAuthIdentity, gcloud_default_project, list_accessible_projects,
        load_credential,
    },
    model, reqwest, spec, unlisted, vertex,
};

pub(super) use rig_core::providers::gemini::PROVIDER_NAME;

const VERTEX_EXPRESS_HOST: &str = "https://aiplatform.googleapis.com";
const PROBE_MODELS: &[&str] = &[
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-4-neon",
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

#[derive(Clone, Debug, Eq, PartialEq)]
enum OAuthEndpoint {
    GenerativeLanguage,
    VertexProject(String),
}

static KEY_ENDPOINTS: Mutex<Option<HashMap<[u8; 32], ApiKeyEndpoint>>> = Mutex::const_new(None);
static OAUTH_ENDPOINTS: Mutex<Option<HashMap<[u8; 32], OAuthEndpoint>>> = Mutex::const_new(None);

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
/// cached Vertex Express / Vertex OAuth auto-detection).
pub(super) async fn resolve_target(
    endpoint: Option<&Endpoint>,
) -> Result<Option<ResolvedGeminiTarget>> {
    let Some(credential) = load_credential(PROVIDER_NAME).await? else {
        return Ok(None);
    };
    let base_url = base_url_of(endpoint);
    if base_url.is_none()
        && let GoogleCredential::ApiKey(key) = &credential
        && key.starts_with("AQ.")
        && resolve_aq_endpoint(key, BASE_URL, VERTEX_EXPRESS_HOST).await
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
        && resolve_aq_endpoint(key, gl_base, vertex_host).await == ApiKeyEndpoint::VertexExpress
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

async fn resolve_aq_endpoint(key: &str, gl_base: &str, vertex_host: &str) -> ApiKeyEndpoint {
    if let Some(found) = cached_endpoint(key).await {
        return found;
    }
    let http = Http::default();
    if probe_count_tokens(&http, Some(key), &format!("{gl_base}/v1beta/models")).await {
        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
        return ApiKeyEndpoint::GenerativeLanguage;
    }
    if probe_count_tokens(
        &http,
        Some(key),
        &format!("{vertex_host}/v1/publishers/google/models"),
    )
    .await
    {
        cache_endpoint(key, ApiKeyEndpoint::VertexExpress).await;
        return ApiKeyEndpoint::VertexExpress;
    }
    ApiKeyEndpoint::GenerativeLanguage
}

/// Lists Google Gemini models for the configured credential, or none while
/// unconfigured.
pub(super) async fn models(endpoint: Option<&Endpoint>) -> Result<Vec<ModelSpec>> {
    let Some(credential) = load_credential(PROVIDER_NAME).await? else {
        return Ok(Vec::new());
    };
    models_with(credential, endpoint, BASE_URL, VERTEX_EXPRESS_HOST).await
}

async fn try_vertex_express(
    http: &Http,
    api_key: Option<&str>,
    custom_base: Option<&str>,
    vertex_host: &str,
    filed: ProviderId,
) -> Option<Vec<ModelSpec>> {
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
    Some(vertex::express_gemini_models(filed))
}

async fn try_vertex_oauth(
    identity: Option<&OAuthIdentity>,
    endpoint: Option<&Endpoint>,
    custom_base: Option<&str>,
    vertex_host: &str,
    filed: ProviderId,
) -> Option<Vec<ModelSpec>> {
    if custom_base.is_some() {
        return None;
    }
    let identity = identity?;
    let _project = resolve_vertex_oauth_project(identity, endpoint, vertex_host).await?;
    Some(vertex::express_gemini_models(filed))
}

async fn models_with(
    credential: GoogleCredential,
    endpoint: Option<&Endpoint>,
    default_base: &str,
    vertex_host: &str,
) -> Result<Vec<ModelSpec>> {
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
            let specs = specs_from_listed(filed, listed);
            if !specs.is_empty() {
                if custom_base.is_none() {
                    if let Some(key) = api_key.as_deref() {
                        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                    } else if let Some(identity) = identity.as_ref() {
                        cache_oauth_endpoint(identity, OAuthEndpoint::GenerativeLanguage).await;
                    }
                }
                return Ok(specs);
            }
            if probe_count_tokens(&http, api_key.as_deref(), &format!("{root}/v1beta/models")).await
            {
                tracing::warn!(
                    "Gemini /v1beta/models returned no usable models; using built-in catalog after verifying credential"
                );
                if custom_base.is_none() {
                    if let Some(key) = api_key.as_deref() {
                        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                    } else if let Some(identity) = identity.as_ref() {
                        cache_oauth_endpoint(identity, OAuthEndpoint::GenerativeLanguage).await;
                    }
                }
                return Ok(catalog_models(filed));
            }
            bail!("Gemini /v1beta/models returned no usable models")
        }
        Err(ListError::UnsupportedTokenType(error)) => {
            if let Some(models) = try_vertex_express(
                &http,
                api_key.as_deref(),
                custom_base.as_deref(),
                vertex_host,
                filed,
            )
            .await
            {
                return Ok(models);
            }
            Err(error)
        }
        Err(ListError::InvalidApiKey(error)) => Err(error),
        Err(ListError::FallbackEligible(error)) => {
            if probe_count_tokens(&http, api_key.as_deref(), &format!("{root}/v1beta/models")).await
            {
                tracing::warn!(
                    "Gemini /v1beta/models failed ({error:#}); using built-in catalog after verifying credential"
                );
                if custom_base.is_none() {
                    if let Some(key) = api_key.as_deref() {
                        cache_endpoint(key, ApiKeyEndpoint::GenerativeLanguage).await;
                    } else if let Some(identity) = identity.as_ref() {
                        cache_oauth_endpoint(identity, OAuthEndpoint::GenerativeLanguage).await;
                    }
                }
                return Ok(catalog_models(filed));
            }
            if api_key.as_deref().is_some_and(|key| key.starts_with("AQ."))
                && let Some(models) = try_vertex_express(
                    &http,
                    api_key.as_deref(),
                    custom_base.as_deref(),
                    vertex_host,
                    filed,
                )
                .await
            {
                return Ok(models);
            }
            if let Some(models) = try_vertex_oauth(
                identity.as_ref(),
                endpoint,
                custom_base.as_deref(),
                vertex_host,
                filed,
            )
            .await
            {
                return Ok(models);
            }
            Err(error)
        }
        Err(ListError::Fatal(error)) => {
            if api_key.as_deref().is_some_and(|key| key.starts_with("AQ."))
                && let Some(models) = try_vertex_express(
                    &http,
                    api_key.as_deref(),
                    custom_base.as_deref(),
                    vertex_host,
                    filed,
                )
                .await
            {
                return Ok(models);
            }
            if let Some(models) = try_vertex_oauth(
                identity.as_ref(),
                endpoint,
                custom_base.as_deref(),
                vertex_host,
                filed,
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
        let Some(entry) = entry.as_object() else {
            continue;
        };
        if let Some(methods) = entry
            .get("supportedGenerationMethods")
            .and_then(Value::as_array)
            && !methods
                .iter()
                .any(|method| method.as_str() == Some("generateContent"))
        {
            continue;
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
        let Some(id) = name.or(base_id) else {
            continue;
        };
        let display_name = entry
            .get("displayName")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_owned);
        models.push(ListedModel {
            id: id.to_owned(),
            display_name,
        });
    }
    let next = object
        .get("nextPageToken")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(str::to_owned);
    Ok((models, next))
}

fn specs_from_listed(vendor: ProviderId, listed: Vec<ListedModel>) -> Vec<ModelSpec> {
    let catalog = Catalog::builtin();
    let mut seen = HashSet::new();
    listed
        .into_iter()
        .filter(|model| seen.insert(model.id.clone()))
        .filter_map(|model| {
            let found = catalog.get(vendor, &model.id).map(|found| {
                let mut spec = found.spec.clone();
                spec.id = model.id.clone();
                spec
            });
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
            Some(found.unwrap_or_else(|| {
                let name = model.display_name.unwrap_or_else(|| model.id.clone());
                unlisted(vendor, &model.id).with_display_name(name)
            }))
        })
        .collect()
}

fn catalog_models(vendor: ProviderId) -> Vec<ModelSpec> {
    let mut listed: Vec<ModelSpec> = Catalog::builtin()
        .iter()
        .filter(|spec| spec.provider.vendor() == vendor.vendor())
        .filter(|spec| {
            !spec.details.output.is_some_and(|output| output.image)
                && (spec.tools || spec.structured_output)
        })
        .cloned()
        .collect();
    listed.sort_by(|left, right| left.id.cmp(&right.id));
    listed
}

/// Verifies that the credential is accepted on `models_base` via a free
/// `:countTokens` request, failing closed on any auth or transport error.
async fn probe_count_tokens(http: &Http, api_key: Option<&str>, models_base: &str) -> bool {
    let Ok(client) = reqwest() else {
        return false;
    };
    let models_base = models_base.trim_end_matches('/');
    for probe_model in PROBE_MODELS {
        let uri = format!("{models_base}/{probe_model}:countTokens");
        let mut builder = http::Request::post(uri).header(CONTENT_TYPE, "application/json");
        if let Some(key) = api_key {
            builder = builder.header("x-goog-api-key", key);
        }
        let Ok((parts, ())) = builder.body(()).map(http::Request::into_parts) else {
            return false;
        };
        let Ok(parts) = http.authorized(parts).await else {
            return false;
        };
        let response = client
            .request(parts.method, parts.uri.to_string())
            .headers(parts.headers)
            .body(PROBE_BODY)
            .timeout(PROBE_TIMEOUT)
            .send()
            .await;
        match response {
            Ok(response) if response.status().is_success() => return true,
            Ok(response) if response.status() == StatusCode::NOT_FOUND => continue,
            _ => return false,
        }
    }
    false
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
        let specs = specs_from_listed(vendor, listed);
        let ids: Vec<&str> = specs.iter().map(|spec| spec.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "gemini-2.5-flash",
                "gemini-2.5-flash-20250601",
                "gemini-next-gen",
            ]
        );
        assert!(
            specs
                .iter()
                .all(|spec| spec.provider.vendor() == PROVIDER_NAME)
        );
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
        )
        .await
        .unwrap();
        assert!(models.iter().any(|m| m.id == "gemini-2.5-flash"));
        assert!(models.iter().all(|m| m.provider.vendor() == PROVIDER_NAME));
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
        )
        .await
        .unwrap();
        assert!(models.iter().any(|m| m.id == "gemini-3.8-flash"));
        assert!(models.iter().all(|m| m.provider.vendor() == PROVIDER_NAME));

        let connected = connect_with(
            "gemini-3.8-flash",
            GoogleCredential::ApiKey(key),
            None,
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
        )
        .await
        .unwrap();
        let ids: Vec<&str> = paged.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["gemini-2.5-flash", "gemini-2.5-pro"]);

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
        )
        .await
        .unwrap();
        assert!(fallback.iter().any(|m| m.id == "gemini-2.5-flash"));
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

        let models = models_with(cred.clone(), None, &gl_base, &vertex_base)
            .await
            .unwrap();
        assert!(!models.is_empty());
        assert!(models.iter().all(|m| m.provider.vendor() == PROVIDER_NAME));

        let connected = connect_with_bases("gemini-3.8-flash", cred, None, &gl_base, &vertex_base)
            .await
            .unwrap();
        assert_eq!(connected.spec().unwrap().provider.vendor(), PROVIDER_NAME);
    }
}

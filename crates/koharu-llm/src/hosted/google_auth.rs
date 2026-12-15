//! Google Cloud & Google AI authentication shared by `gcp.gemini` and `vertexai`:
//!
//! - Plain API keys (Google AI Studio or Vertex AI Express Mode)
//! - Google Cloud Service Account JSON (`type: "service_account"`, RS256 JWT assertion)
//! - Google Cloud Authorized User / ADC JSON (`type: "authorized_user"`, OAuth2 refresh token)
//! - Browser OAuth 2.0 PKCE loopback sign-in using a Google Cloud Desktop OAuth client JSON
//!   (stored encrypted under `google-oauth-client`), or via official `gcloud` ADC sign-in.

use std::{
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, bail};
use base64::{Engine as _, prelude::BASE64_URL_SAFE_NO_PAD};
use futures::future::BoxFuture;
use http::{HeaderValue, header::AUTHORIZATION, request::Parts};
use koharu_config::secrets;
use oauth2::{CsrfToken, PkceCodeChallenge};
use rig_core::providers::auth::loopback::{Loopback, LoopbackHost};
use ring::{rand::SystemRandom, rsa::KeyPair, signature::RSA_PKCS1_SHA256};
use rustls_pki_types::{PrivateKeyDer, pem::PemObject as _};
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::Command,
    sync::Mutex,
};

use super::{SignIn, SignInPrompt, reqwest};

/// Secret key holding a user-supplied Google Cloud Desktop OAuth client JSON.
pub(crate) const OAUTH_CLIENT_SECRET: &str = "google-oauth-client";

const DEFAULT_AUTH_URI: &str = "https://accounts.google.com/o/oauth2/v2/auth";
const DEFAULT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
const REVOKE_URI: &str = "https://oauth2.googleapis.com/revoke";
const CLOUD_PLATFORM_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
#[cfg(test)]
const GENERATIVE_LANGUAGE_SCOPE: &str =
    "https://www.googleapis.com/auth/generative-language.retriever";
const OAUTH_SCOPES: &str = "https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/generative-language.retriever";

fn scopes_for_vendor(vendor: &str) -> &'static str {
    if vendor == super::vertex::PROVIDER_NAME {
        CLOUD_PLATFORM_SCOPE
    } else {
        OAUTH_SCOPES
    }
}
const JWT_LIFETIME_SECS: u64 = 3600;
const SIGN_IN_TIMEOUT: Duration = Duration::from_secs(300);
const TOKEN_SKEW: Duration = Duration::from_secs(60);

/// Parsed Google credential stored in Koharu's encrypted secrets under a vendor.
#[derive(Clone)]
pub(crate) enum GoogleCredential {
    /// Google AI Studio or Vertex AI Express Mode API key (`x-goog-api-key`).
    ApiKey(String),
    /// Google Cloud Service Account JSON (`Authorization: Bearer` via RS256 JWT).
    ServiceAccount(Arc<ServiceAccount>),
    /// Google Cloud ADC / OAuth 2.0 user credentials (`Authorization: Bearer` via refresh token).
    AuthorizedUser(Arc<AuthorizedUser>),
}

/// OAuth-backed Google identity capable of producing short-lived Bearer tokens.
#[derive(Clone)]
pub(crate) enum OAuthIdentity {
    ServiceAccount(Arc<ServiceAccount>),
    AuthorizedUser(Arc<AuthorizedUser>),
}

impl OAuthIdentity {
    /// Stable SHA-256 fingerprint of this identity, used to cache resolved
    /// API endpoints without retaining secrets in cache keys.
    pub(crate) fn fingerprint(&self) -> [u8; 32] {
        let (a, b, c) = match self {
            Self::ServiceAccount(sa) => (
                sa.client_email.as_str(),
                sa.private_key.as_str(),
                sa.token_uri(),
            ),
            Self::AuthorizedUser(user) => (
                user.client_id.as_str(),
                user.refresh_token.as_str(),
                user.token_uri(),
            ),
        };
        let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
        ctx.update(a.as_bytes());
        ctx.update(b"\0");
        ctx.update(b.as_bytes());
        ctx.update(b"\0");
        ctx.update(c.as_bytes());
        let hash = ctx.finish();
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(hash.as_ref());
        bytes
    }

    /// GCP project embedded in the credential JSON (`project_id` or `quota_project_id`).
    pub(crate) fn embedded_project(&self) -> Option<&str> {
        match self {
            Self::ServiceAccount(sa) => sa.project_id.as_deref(),
            Self::AuthorizedUser(user) => user.quota_project_id.as_deref(),
        }
        .map(str::trim)
        .filter(|project| !project.is_empty())
    }
}

#[derive(Clone, Deserialize)]
pub(crate) struct ServiceAccount {
    client_email: String,
    private_key: String,
    private_key_id: Option<String>,
    pub(crate) project_id: Option<String>,
    token_uri: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct AuthorizedUser {
    #[serde(rename = "type")]
    kind: String,
    client_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    client_secret: String,
    refresh_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) quota_project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    token_uri: Option<String>,
}

#[derive(Clone, Deserialize)]
pub(crate) struct DesktopOAuthClient {
    client_id: String,
    #[serde(default)]
    client_secret: String,
    #[serde(default)]
    project_id: Option<String>,
    #[serde(default)]
    auth_uri: Option<String>,
    #[serde(default)]
    token_uri: Option<String>,
}

impl DesktopOAuthClient {
    fn auth_uri(&self) -> &str {
        self.auth_uri
            .as_deref()
            .filter(|uri| !uri.trim().is_empty())
            .unwrap_or(DEFAULT_AUTH_URI)
    }

    fn token_uri(&self) -> &str {
        self.token_uri
            .as_deref()
            .filter(|uri| !uri.trim().is_empty())
            .unwrap_or(DEFAULT_TOKEN_URI)
    }
}

impl ServiceAccount {
    fn token_uri(&self) -> &str {
        self.token_uri
            .as_deref()
            .filter(|uri| !uri.trim().is_empty())
            .unwrap_or(DEFAULT_TOKEN_URI)
    }

    fn key_pair(&self) -> Result<KeyPair> {
        let key = PrivateKeyDer::from_pem_slice(self.private_key.as_bytes())
            .context("Google service account `private_key` is not a valid PEM private key")?;
        match key {
            PrivateKeyDer::Pkcs8(der) => KeyPair::from_pkcs8(der.secret_pkcs8_der()),
            PrivateKeyDer::Pkcs1(der) => KeyPair::from_der(der.secret_pkcs1_der()),
            _ => bail!("Google service account `private_key` must be an RSA key"),
        }
        .map_err(|_| anyhow::anyhow!("Google service account `private_key` is not a valid RSA key"))
    }

    /// Signs a Google OAuth2 RS256 JWT assertion (RFC 7523).
    pub(crate) fn sign_jwt(&self, issued_at: u64) -> Result<String> {
        let key_pair = self.key_pair()?;
        let mut header = Map::from_iter([
            ("alg".to_owned(), Value::String("RS256".to_owned())),
            ("typ".to_owned(), Value::String("JWT".to_owned())),
        ]);
        if let Some(kid) = self
            .private_key_id
            .as_deref()
            .filter(|kid| !kid.trim().is_empty())
        {
            header.insert("kid".to_owned(), Value::String(kid.to_owned()));
        }
        let claims = json!({
            "iss": self.client_email,
            "scope": CLOUD_PLATFORM_SCOPE,
            "aud": self.token_uri(),
            "iat": issued_at,
            "exp": issued_at + JWT_LIFETIME_SECS,
        });
        let header = BASE64_URL_SAFE_NO_PAD.encode(serde_json::to_vec(&header)?);
        let claims = BASE64_URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims)?);
        let signing_input = format!("{header}.{claims}");
        let mut signature = vec![0u8; key_pair.public().modulus_len()];
        key_pair
            .sign(
                &RSA_PKCS1_SHA256,
                &SystemRandom::new(),
                signing_input.as_bytes(),
                &mut signature,
            )
            .map_err(|_| anyhow::anyhow!("couldn't sign Google OAuth2 assertion"))?;
        let signature = BASE64_URL_SAFE_NO_PAD.encode(&signature);
        Ok(format!("{signing_input}.{signature}"))
    }
}

impl AuthorizedUser {
    fn token_uri(&self) -> &str {
        self.token_uri
            .as_deref()
            .filter(|uri| !uri.trim().is_empty())
            .unwrap_or(DEFAULT_TOKEN_URI)
    }

    fn identity_key(&self) -> (String, String, String) {
        (
            self.client_id.clone(),
            self.refresh_token.clone(),
            self.token_uri().to_owned(),
        )
    }
}

struct CachedToken {
    /// Identifies the service account or authorized user this token belongs to,
    /// so replacing the stored secret immediately invalidates any cached token.
    identity: (String, String, String),
    access_token: String,
    expires_at: u64,
}

static TOKEN: Mutex<Option<CachedToken>> = Mutex::const_new(None);

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// Parses a Google Cloud Desktop OAuth client JSON (`{"installed": {...}}`,
/// `{"web": {...}}`, or flat `{"client_id": ...}`). Fails closed if invalid.
pub(crate) fn parse_oauth_client(raw: &str) -> Result<DesktopOAuthClient> {
    let value: Value = serde_json::from_str(raw.trim())
        .context("Google OAuth client credential is not valid JSON")?;
    let inner = value
        .get("installed")
        .or_else(|| value.get("web"))
        .unwrap_or(&value);
    let client: DesktopOAuthClient = serde_json::from_value(inner.clone())
        .context("Google OAuth client JSON is missing `client_id`")?;
    if client.client_id.trim().is_empty() {
        bail!("Google OAuth client JSON has an empty `client_id`");
    }
    url::Url::parse(client.auth_uri())
        .context("Google OAuth client JSON has an invalid `auth_uri`")?;
    url::Url::parse(client.token_uri())
        .context("Google OAuth client JSON has an invalid `token_uri`")?;
    Ok(client)
}

/// Validates a Google OAuth client JSON before storing it.
pub(crate) fn validate_oauth_client(raw: &str) -> Result<()> {
    parse_oauth_client(raw).map(|_| ())
}

/// Parses and validates a Google credential (API key, `service_account` JSON,
/// or `authorized_user` ADC JSON). Fails closed on malformed JSON or unsupported types.
pub(crate) fn parse_credential(raw: &str) -> Result<GoogleCredential> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Google credential cannot be empty");
    }
    if !trimmed.starts_with('{') {
        if trimmed.chars().any(char::is_whitespace) || HeaderValue::from_str(trimmed).is_err() {
            bail!("Google API key contains invalid characters");
        }
        return Ok(GoogleCredential::ApiKey(trimmed.to_owned()));
    }
    let value: Value = serde_json::from_str(trimmed)
        .context("Google credential starts with `{` but is not valid JSON")?;
    if value.get("installed").is_some() || value.get("web").is_some() {
        bail!(
            "this is a Google OAuth client JSON — load it with Sign in with Google instead of saving it as a raw key"
        );
    }
    match value.get("type").and_then(Value::as_str) {
        Some("authorized_user") => {
            let user: AuthorizedUser = serde_json::from_value(value)
                .context("Google authorized_user JSON is missing required fields")?;
            if user.client_id.trim().is_empty() {
                bail!("Google authorized_user JSON is missing `client_id`");
            }
            if user.refresh_token.trim().is_empty() {
                bail!("Google authorized_user JSON is missing `refresh_token`");
            }
            url::Url::parse(user.token_uri())
                .context("Google authorized_user JSON has an invalid `token_uri`")?;
            Ok(GoogleCredential::AuthorizedUser(Arc::new(user)))
        }
        None | Some("service_account") => {
            let sa: ServiceAccount = serde_json::from_value(value)
                .context("Google service account JSON is missing required fields")?;
            if sa.client_email.trim().is_empty() {
                bail!("Google service account JSON is missing `client_email`");
            }
            if sa.private_key.trim().is_empty() {
                bail!("Google service account JSON is missing `private_key`");
            }
            // Validate the RSA key upfront so bad keys fail closed on save.
            sa.key_pair()?;
            Ok(GoogleCredential::ServiceAccount(Arc::new(sa)))
        }
        Some(other) => bail!(
            "unsupported Google credential type `{other}` (expected `service_account` or `authorized_user`)"
        ),
    }
}

/// Validates a Google credential before storing it.
pub(crate) fn validate_credential(raw: &str) -> Result<()> {
    parse_credential(raw).map(|_| ())
}

pub(crate) async fn load_credential(vendor: &str) -> Result<Option<GoogleCredential>> {
    let Some(secret) = secrets::get(vendor).await? else {
        return Ok(None);
    };
    parse_credential(secret.expose_secret()).map(Some)
}

#[derive(Deserialize)]
struct TokenReply {
    access_token: String,
    expires_in: Option<u64>,
    refresh_token: Option<String>,
}

/// Returns a fresh OAuth2 access token for `identity`, caching it until 60s before expiry.
async fn access_token(identity: &OAuthIdentity) -> Result<String> {
    let key = match identity {
        OAuthIdentity::ServiceAccount(sa) => (
            sa.client_email.clone(),
            sa.private_key.clone(),
            sa.token_uri().to_owned(),
        ),
        OAuthIdentity::AuthorizedUser(user) => user.identity_key(),
    };
    let mut cached = TOKEN.lock().await;
    if let Some(token) = cached.as_ref()
        && token.identity == key
        && token.expires_at > now() + TOKEN_SKEW.as_secs()
    {
        return Ok(token.access_token.clone());
    }
    let issued_at = now();
    let response = match identity {
        OAuthIdentity::ServiceAccount(sa) => {
            let assertion = sa.sign_jwt(issued_at)?;
            reqwest()?
                .post(sa.token_uri())
                .form(&[
                    ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
                    ("assertion", assertion.as_str()),
                ])
                .send()
                .await
                .context("couldn't reach Google's OAuth2 token endpoint")?
        }
        OAuthIdentity::AuthorizedUser(user) => {
            let mut form: Vec<(&str, &str)> = vec![
                ("grant_type", "refresh_token"),
                ("client_id", user.client_id.as_str()),
                ("refresh_token", user.refresh_token.as_str()),
            ];
            if !user.client_secret.is_empty() {
                form.push(("client_secret", user.client_secret.as_str()));
            }
            reqwest()?
                .post(user.token_uri())
                .form(&form)
                .send()
                .await
                .context("couldn't reach Google's OAuth2 token endpoint")?
        }
    };
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        bail!("Google OAuth2 token exchange failed ({status}): {body}");
    }
    let reply: TokenReply = response
        .json()
        .await
        .context("Google OAuth2 token response was not valid JSON")?;
    let expires_at = issued_at + reply.expires_in.unwrap_or(JWT_LIFETIME_SECS);
    let access_token = reply.access_token.clone();
    *cached = Some(CachedToken {
        identity: key,
        access_token: reply.access_token,
        expires_at,
    });
    Ok(access_token)
}

/// Attaches a Google OAuth2 bearer token (and optional `x-goog-user-project` quota
/// header for `authorized_user` credentials) to each outgoing request.
pub(crate) struct Bearer {
    identity: OAuthIdentity,
    quota_project: Option<String>,
    strip_api_key: bool,
}

impl Bearer {
    pub(crate) fn new(identity: OAuthIdentity, quota_project: Option<String>) -> Self {
        Self {
            identity,
            quota_project: quota_project.filter(|project| !project.trim().is_empty()),
            strip_api_key: false,
        }
    }

    /// Strips any placeholder `x-goog-api-key` header placed by rig's `GeminiConfig`.
    pub(crate) fn strip_api_key(mut self) -> Self {
        self.strip_api_key = true;
        self
    }

    fn apply_headers(&self, parts: &mut Parts, token: &str) -> Result<()> {
        if self.strip_api_key {
            parts.headers.remove("x-goog-api-key");
        }
        parts.headers.insert(
            AUTHORIZATION,
            HeaderValue::try_from(format!("Bearer {token}"))?,
        );
        if matches!(self.identity, OAuthIdentity::AuthorizedUser(_))
            && let Some(project) = &self.quota_project
        {
            parts.headers.insert(
                "x-goog-user-project",
                HeaderValue::try_from(project.as_str())?,
            );
        }
        Ok(())
    }
}

impl SignIn for Bearer {
    fn authorize<'a>(&'a self, parts: &'a mut Parts) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let token = access_token(&self.identity).await?;
            self.apply_headers(parts, &token)
        })
    }
}

/// Builds Google's OAuth 2.0 authorization URL with PKCE S256 and offline refresh access.
fn authorization_url(
    vendor: &str,
    client: &DesktopOAuthClient,
    redirect_uri: &str,
    state: &str,
    challenge: &str,
) -> Result<String> {
    let mut url = url::Url::parse(client.auth_uri())?;
    url.query_pairs_mut()
        .append_pair("client_id", client.client_id.trim())
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("response_type", "code")
        .append_pair("scope", scopes_for_vendor(vendor))
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", state)
        .append_pair("access_type", "offline")
        .append_pair("prompt", "consent");
    Ok(url.into())
}

/// Signs in with Google via browser OAuth 2.0 PKCE loopback when a Google Cloud
/// Desktop OAuth client JSON is stored under `google-oauth-client`, or via the
/// official `gcloud auth application-default login` CLI / existing ADC file.
pub(crate) async fn sign_in(
    vendor: &str,
    prompt: impl Fn(SignInPrompt) + Send + Sync + 'static,
) -> Result<()> {
    if let Some(raw) = secrets::get(OAUTH_CLIENT_SECRET).await? {
        let client = parse_oauth_client(raw.expose_secret())?;
        return sign_in_with_oauth_client(vendor, &client, prompt).await;
    }
    if let Some(gcloud) = find_gcloud() {
        return sign_in_with_gcloud(vendor, gcloud, prompt).await;
    }
    if let Some(path) = adc_path().filter(|path| path.is_file()) {
        return import_adc_file(vendor, &path).await;
    }
    bail!(
        "Google sign-in needs either a Google Cloud Desktop OAuth client JSON (load it with the JSON button) or the gcloud CLI installed"
    );
}

async fn sign_in_with_oauth_client(
    vendor: &str,
    client: &DesktopOAuthClient,
    prompt: impl Fn(SignInPrompt) + Send + Sync + 'static,
) -> Result<()> {
    let state = CsrfToken::new_random();
    let (challenge, verifier) = PkceCodeChallenge::new_random_sha256();
    let listener = Loopback::new("Google AI", LoopbackHost::Ipv4, [0], "/oauth2callback")
        .with_app_name("Koharu")
        .listen(state.secret().clone(), Instant::now() + SIGN_IN_TIMEOUT)
        .context("couldn't start local callback listener for Google sign-in")?;
    let redirect_uri = listener.redirect_uri().to_owned();
    let url = authorization_url(
        vendor,
        client,
        &redirect_uri,
        state.secret(),
        challenge.as_str(),
    )?;
    prompt(SignInPrompt {
        url,
        opened: false,
        code: None,
    });
    let received = listener
        .code()
        .await
        .context("Google sign-in did not complete in the browser")?;
    let code = received.code().to_owned();
    let issued_at = now();
    let mut form: Vec<(&str, &str)> = vec![
        ("grant_type", "authorization_code"),
        ("code", code.as_str()),
        ("redirect_uri", redirect_uri.as_str()),
        ("client_id", client.client_id.trim()),
        ("code_verifier", verifier.secret().as_str()),
    ];
    if !client.client_secret.trim().is_empty() {
        form.push(("client_secret", client.client_secret.trim()));
    }
    let exchanged = async {
        let response = reqwest()?
            .post(client.token_uri())
            .form(&form)
            .send()
            .await
            .context("couldn't reach Google's OAuth2 token endpoint")?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            bail!("Google OAuth2 token exchange failed ({status}): {body}");
        }
        let reply: TokenReply = response
            .json()
            .await
            .context("Google OAuth2 token response was not valid JSON")?;
        let refresh_token = reply
            .refresh_token
            .filter(|token| !token.trim().is_empty())
            .context(
                "Google did not return a refresh token; revoke prior app access and try again",
            )?;
        Ok::<_, anyhow::Error>((reply.access_token, reply.expires_in, refresh_token))
    }
    .await;

    let (access_token, expires_in, refresh_token) = match exchanged {
        Ok(tokens) => {
            received.succeeded();
            tokens
        }
        Err(error) => {
            received.failed(&format!("{error:#}"));
            return Err(error);
        }
    };

    let user = AuthorizedUser {
        kind: "authorized_user".to_owned(),
        client_id: client.client_id.trim().to_owned(),
        client_secret: client.client_secret.trim().to_owned(),
        refresh_token,
        quota_project_id: client
            .project_id
            .as_deref()
            .map(str::trim)
            .filter(|project| !project.is_empty())
            .map(str::to_owned),
        token_uri: (client.token_uri() != DEFAULT_TOKEN_URI).then(|| client.token_uri().to_owned()),
    };
    let record = SecretString::from(serde_json::to_string(&user)?);
    let identity = user.identity_key();
    let expires_at = issued_at + expires_in.unwrap_or(JWT_LIFETIME_SECS);
    secrets::set(vendor, record).await?;
    *TOKEN.lock().await = Some(CachedToken {
        identity,
        access_token,
        expires_at,
    });
    Ok(())
}

/// Standard location of Google Cloud Application Default Credentials.
fn adc_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        dirs::config_dir().map(|dir| {
            dir.join("gcloud")
                .join("application_default_credentials.json")
        })
    }
    #[cfg(not(windows))]
    {
        dirs::home_dir().map(|home| {
            home.join(".config")
                .join("gcloud")
                .join("application_default_credentials.json")
        })
    }
}

fn find_gcloud() -> Option<PathBuf> {
    #[cfg(windows)]
    let candidates = ["gcloud.cmd", "gcloud.exe", "gcloud"];
    #[cfg(not(windows))]
    let candidates = ["gcloud"];

    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            for bin in candidates {
                let candidate = dir.join(bin);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    #[cfg(not(windows))]
    {
        let mut extra = vec![
            PathBuf::from("/opt/homebrew/bin/gcloud"),
            PathBuf::from("/usr/local/bin/gcloud"),
        ];
        if let Some(home) = dirs::home_dir() {
            extra.push(home.join("google-cloud-sdk/bin/gcloud"));
        }
        for candidate in extra {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Returns the user's configured default GCP project from `gcloud config get-value project`, if any.
pub(crate) async fn gcloud_default_project() -> Option<String> {
    let gcloud = find_gcloud()?;
    let output = Command::new(gcloud)
        .args(["config", "get-value", "project"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .await
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let project = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if project.is_empty() || project.eq_ignore_ascii_case("(unset)") {
        None
    } else {
        Some(project)
    }
}

/// Lists active GCP projects accessible to `identity` via Cloud Resource Manager.
pub(crate) async fn list_accessible_projects(identity: &OAuthIdentity) -> Vec<String> {
    let Ok(token) = access_token(identity).await else {
        return Vec::new();
    };
    let Ok(client) = reqwest() else {
        return Vec::new();
    };
    let Ok(response) = client
        .get("https://cloudresourcemanager.googleapis.com/v1/projects?filter=lifecycleState:ACTIVE")
        .bearer_auth(token)
        .timeout(Duration::from_secs(8))
        .send()
        .await
    else {
        return Vec::new();
    };
    if !response.status().is_success() {
        return Vec::new();
    }
    let Ok(body) = response.json::<Value>().await else {
        return Vec::new();
    };
    body.get("projects")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            entry
                .get("projectId")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_owned)
        })
        .collect()
}

async fn sign_in_with_gcloud(
    vendor: &str,
    gcloud: PathBuf,
    prompt: impl Fn(SignInPrompt) + Send + Sync + 'static,
) -> Result<()> {
    // Do NOT pass `--scopes` with `generative-language.retriever`: Google blocks
    // gcloud's built-in OAuth client whenever non-default scopes are requested
    // without `--client-id-file` ("This app is blocked"). Default ADC scopes
    // grant `cloud-platform`, which works directly on Vertex AI and via
    // Vertex AI routing under `gcp.gemini`.
    let mut child = Command::new(&gcloud)
        .args(["auth", "application-default", "login"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("couldn't launch {}", gcloud.display()))?;

    let mut notified = false;
    if let Some(stderr) = child.stderr.take() {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if let Some(url) = extract_google_auth_url(&line) {
                notified = true;
                prompt(SignInPrompt {
                    url,
                    opened: true,
                    code: None,
                });
            }
        }
    }
    if !notified {
        prompt(SignInPrompt {
            url: DEFAULT_AUTH_URI.to_owned(),
            opened: true,
            code: None,
        });
    }
    let status = child.wait().await?;
    if !status.success() {
        bail!("`gcloud auth application-default login` exited with {status}");
    }
    let path = adc_path().context("couldn't locate gcloud application_default_credentials.json")?;
    import_adc_file(vendor, &path).await
}

fn extract_google_auth_url(line: &str) -> Option<String> {
    line.split_whitespace()
        .find(|word| word.starts_with("https://accounts.google.com/"))
        .map(str::to_owned)
}

async fn import_adc_file(vendor: &str, path: &std::path::Path) -> Result<()> {
    let raw = fs_err::tokio::read_to_string(path)
        .await
        .with_context(|| format!("couldn't read {}", path.display()))?;
    let GoogleCredential::AuthorizedUser(user) = parse_credential(&raw)? else {
        bail!(
            "{} does not contain an `authorized_user` credential",
            path.display()
        );
    };
    let mut user = (*user).clone();
    if user
        .quota_project_id
        .as_deref()
        .is_none_or(|project| project.trim().is_empty())
    {
        user.quota_project_id = gcloud_default_project().await;
    }
    let record = SecretString::from(serde_json::to_string(&user)?);
    secrets::set(vendor, record).await?;
    Ok(())
}

/// Signs out of Google on `vendor`: revokes the refresh token if present and
/// deletes the stored credential.
pub(crate) async fn sign_out(vendor: &str) -> Result<()> {
    if let Ok(Some(GoogleCredential::AuthorizedUser(user))) = load_credential(vendor).await {
        let key = user.identity_key();
        let mut cached = TOKEN.lock().await;
        if cached.as_ref().is_some_and(|token| token.identity == key) {
            *cached = None;
        }
        drop(cached);
        if let Ok(client) = reqwest()
            && let Err(error) = client
                .post(REVOKE_URI)
                .form(&[("token", user.refresh_token.as_str())])
                .send()
                .await
        {
            tracing::warn!("Google didn't revoke {vendor}'s sign-in: {error:#}");
        }
    }
    Ok(secrets::delete(vendor).await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_authorized_user_adc_json_and_fails_closed_on_invalid_shapes() {
        let adc = json!({
            "type": "authorized_user",
            "client_id": "123.apps.googleusercontent.com",
            "client_secret": "secret",
            "refresh_token": "1//refresh-token",
            "quota_project_id": "demo-project",
        })
        .to_string();
        let GoogleCredential::AuthorizedUser(user) = parse_credential(&adc).unwrap() else {
            panic!("expected authorized_user");
        };
        assert_eq!(user.client_id, "123.apps.googleusercontent.com");
        assert_eq!(user.quota_project_id.as_deref(), Some("demo-project"));

        // Desktop OAuth client JSONs are rejected as raw vendor credentials.
        let oauth_client = json!({
            "installed": {
                "client_id": "123.apps.googleusercontent.com",
                "client_secret": "secret",
                "project_id": "demo-project",
            }
        })
        .to_string();
        assert!(parse_credential(&oauth_client).is_err());
        let parsed = parse_oauth_client(&oauth_client).unwrap();
        assert_eq!(parsed.client_id, "123.apps.googleusercontent.com");
        assert_eq!(parsed.project_id.as_deref(), Some("demo-project"));

        // Missing refresh_token fails closed.
        assert!(
            parse_credential(r#"{"type":"authorized_user","client_id":"123","refresh_token":""}"#)
                .is_err()
        );
    }

    #[test]
    fn bearer_strips_placeholder_api_key_and_sets_quota_project_for_authorized_user() {
        let user = Arc::new(AuthorizedUser {
            kind: "authorized_user".to_owned(),
            client_id: "id".to_owned(),
            client_secret: String::new(),
            refresh_token: "rt".to_owned(),
            quota_project_id: Some("manga-gcp".to_owned()),
            token_uri: None,
        });
        let bearer = Bearer::new(
            OAuthIdentity::AuthorizedUser(user),
            Some("manga-gcp".to_owned()),
        )
        .strip_api_key();
        let (mut parts, ()) = http::Request::post("https://generativelanguage.googleapis.com")
            .header("x-goog-api-key", "")
            .body(())
            .unwrap()
            .into_parts();
        bearer.apply_headers(&mut parts, "access-123").unwrap();
        assert!(parts.headers.get("x-goog-api-key").is_none());
        assert_eq!(parts.headers[AUTHORIZATION], "Bearer access-123");
        assert_eq!(parts.headers["x-goog-user-project"], "manga-gcp");
    }

    #[test]
    fn authorization_url_includes_pkce_offline_and_scopes() {
        let client = DesktopOAuthClient {
            client_id: "123.apps.googleusercontent.com".to_owned(),
            client_secret: "secret".to_owned(),
            project_id: Some("p".to_owned()),
            auth_uri: None,
            token_uri: None,
        };
        let url = authorization_url(
            "gcp.gemini",
            &client,
            "http://127.0.0.1:43210/oauth2callback",
            "state-xyz",
            "challenge-abc",
        )
        .unwrap();
        let parsed = url::Url::parse(&url).unwrap();
        let params: std::collections::HashMap<_, _> = parsed.query_pairs().into_owned().collect();
        assert_eq!(parsed.host_str(), Some("accounts.google.com"));
        assert_eq!(params["client_id"], "123.apps.googleusercontent.com");
        assert_eq!(
            params["redirect_uri"],
            "http://127.0.0.1:43210/oauth2callback"
        );
        assert_eq!(params["code_challenge"], "challenge-abc");
        assert_eq!(params["code_challenge_method"], "S256");
        assert_eq!(params["access_type"], "offline");
        assert_eq!(params["prompt"], "consent");
        assert!(params["scope"].contains(CLOUD_PLATFORM_SCOPE));
        assert!(params["scope"].contains(GENERATIVE_LANGUAGE_SCOPE));

        let vertex_url = authorization_url(
            "vertexai",
            &client,
            "http://127.0.0.1:43210/oauth2callback",
            "state-xyz",
            "challenge-abc",
        )
        .unwrap();
        let vertex_parsed = url::Url::parse(&vertex_url).unwrap();
        let vertex_params: std::collections::HashMap<_, _> =
            vertex_parsed.query_pairs().into_owned().collect();
        assert_eq!(vertex_params["scope"], CLOUD_PLATFORM_SCOPE);
    }
}

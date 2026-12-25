//! Free, provider-native input token counting endpoints used by `Batching::Auto`
//! to pack batches against each provider's exact server-side tokenizer:
//! - **Vertex AI Gemini**: `POST .../publishers/google/models/{id}:countTokens`
//!   (free, 3,000 RPM quota; supports `contents`, `systemInstruction`, and
//!   `generationConfig.responseJsonSchema`)
//! - **Vertex AI Anthropic Claude**:
//!   `POST .../publishers/anthropic/models/count-tokens:rawPredict`
//!   (free, 2,000 RPM quota)
//! - **Gemini Developer API (`gcp.gemini`)**:
//!   `POST .../v1beta/models/{id}:countTokens` (using `generateContentRequest`,
//!   or Vertex AI `:countTokens` when an `AQ.` key or OAuth identity routes to Vertex)
//! - **Anthropic Direct (`anthropic`)**: `POST .../v1/messages/count_tokens` (free)
//! - **OpenAI Direct (`openai`)**: `POST .../v1/responses/input_tokens` (free)

use std::time::Duration;

use anyhow::{Context as _, Result, anyhow};
use http::{StatusCode, header::CONTENT_TYPE};
use rig_core::{
    completion::{
        AssistantContent, Message,
        message::{DocumentSourceKind, Image, ImageMediaType, UserContent},
    },
    providers::{anthropic, gemini as rig_gemini, openai},
};
use serde_json::{Map, Value, json};

use super::{
    Endpoint, Http, base_url, endpoint,
    gemini::{self, ResolvedGeminiTarget},
    google_auth::{Bearer, GoogleCredential, OAuthIdentity, load_credential},
    key, reqwest,
    vertex::{
        self, RouteKind, VERTEX_ANTHROPIC_VERSION, endpoint_with_project, host_of, location_of,
        project_of, route_kind, vertex_claude_count_id,
    },
};

const COUNT_TIMEOUT: Duration = Duration::from_secs(15);
const ANTHROPIC_DEFAULT_BASE: &str = "https://api.anthropic.com";
const ANTHROPIC_API_VERSION: &str = "2023-06-01";
const OPENAI_DEFAULT_BASE: &str = "https://api.openai.com/v1";

/// Prospective translation request whose input tokens should be counted by the
/// provider's free token-counting API.
pub struct TokenCountRequest<'a> {
    pub system: &'a str,
    pub history: &'a [Message],
    pub user: &'a Message,
    /// Optional structured output JSON schema (`responseJsonSchema` on Gemini /
    /// Vertex AI, where official docs specify schema size counts toward input tokens).
    pub response_schema: Option<&'a Value>,
}

/// Counts exact input tokens using the provider's free token-counting API when
/// supported. Returns `Ok(None)` when the provider has no token-counting endpoint
/// or no credential is configured; network/HTTP failures return `Err` so callers
/// can log and fall back to the provider's official local formula.
pub(crate) async fn count_tokens(
    vendor: &str,
    id: &str,
    request: &TokenCountRequest<'_>,
) -> Result<Option<u64>> {
    match vendor {
        vertex::PROVIDER_NAME => {
            let ep = endpoint(vendor)?;
            count_vertex_tokens(id, ep.as_ref(), request).await
        }
        rig_gemini::PROVIDER_NAME => {
            let ep = endpoint(vendor)?;
            count_gemini_tokens(id, ep.as_ref(), request).await
        }
        anthropic::PROVIDER_NAME => {
            let Some(api_key) = key(vendor).await? else {
                return Ok(None);
            };
            let base = base_url(vendor)?.unwrap_or_else(|| ANTHROPIC_DEFAULT_BASE.to_owned());
            count_anthropic_direct(&base, &api_key, id, request)
                .await
                .map(Some)
        }
        openai::PROVIDER_NAME => {
            let Some(api_key) = key(vendor).await? else {
                return Ok(None);
            };
            let base = base_url(vendor)?.unwrap_or_else(|| OPENAI_DEFAULT_BASE.to_owned());
            count_openai_direct(&base, &api_key, id, request)
                .await
                .map(Some)
        }
        _ => Ok(None),
    }
}

async fn count_vertex_tokens(
    id: &str,
    endpoint: Option<&Endpoint>,
    request: &TokenCountRequest<'_>,
) -> Result<Option<u64>> {
    let Some(kind) = route_kind(id) else {
        return Ok(None);
    };
    let Some(credential) = load_credential(vertex::PROVIDER_NAME).await? else {
        return Ok(None);
    };
    let resolved = endpoint_with_project(&credential, endpoint).await;
    let ep = resolved.as_ref();
    let base_override = ep
        .and_then(|e| e.base_url.as_ref())
        .map(|u| u.as_str().trim_end_matches('/'));
    match (kind, credential) {
        (RouteKind::Gemini, GoogleCredential::ApiKey(api_key)) => {
            let host = host_of(vertex::DEFAULT_LOCATION, base_override);
            let uri = format!("{host}/v1/publishers/google/models/{id}:countTokens");
            count_vertex_gemini_url(&Http::default(), Some(&api_key), &uri, request)
                .await
                .map(Some)
        }
        (RouteKind::Gemini, GoogleCredential::ServiceAccount(sa)) => {
            let identity = OAuthIdentity::ServiceAccount(sa);
            let project = project_of(ep, &identity)?;
            let location = location_of(ep);
            let host = host_of(&location, base_override);
            let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
            let uri = format!(
                "{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{id}:countTokens"
            );
            count_vertex_gemini_url(&http, None, &uri, request)
                .await
                .map(Some)
        }
        (RouteKind::Gemini, GoogleCredential::AuthorizedUser(user)) => {
            let identity = OAuthIdentity::AuthorizedUser(user);
            let project = project_of(ep, &identity)?;
            let location = location_of(ep);
            let host = host_of(&location, base_override);
            let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
            let uri = format!(
                "{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{id}:countTokens"
            );
            count_vertex_gemini_url(&http, None, &uri, request)
                .await
                .map(Some)
        }
        (RouteKind::Anthropic, GoogleCredential::ServiceAccount(sa)) => {
            let identity = OAuthIdentity::ServiceAccount(sa);
            let project = project_of(ep, &identity)?;
            let location = location_of(ep);
            let host = host_of(&location, base_override);
            let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
            let uri = format!(
                "{host}/v1/projects/{project}/locations/{location}/publishers/anthropic/models/count-tokens:rawPredict"
            );
            count_vertex_claude_url(&http, &uri, id, request)
                .await
                .map(Some)
        }
        (RouteKind::Anthropic, GoogleCredential::AuthorizedUser(user)) => {
            let identity = OAuthIdentity::AuthorizedUser(user);
            let project = project_of(ep, &identity)?;
            let location = location_of(ep);
            let host = host_of(&location, base_override);
            let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));
            let uri = format!(
                "{host}/v1/projects/{project}/locations/{location}/publishers/anthropic/models/count-tokens:rawPredict"
            );
            count_vertex_claude_url(&http, &uri, id, request)
                .await
                .map(Some)
        }
        (RouteKind::Anthropic, GoogleCredential::ApiKey(_)) | (RouteKind::OpenAiMaas, _) => {
            Ok(None)
        }
    }
}

async fn count_gemini_tokens(
    id: &str,
    endpoint: Option<&Endpoint>,
    request: &TokenCountRequest<'_>,
) -> Result<Option<u64>> {
    let Some(target) = gemini::resolve_target_for_model(endpoint, Some(id)).await? else {
        return Ok(None);
    };
    match target {
        ResolvedGeminiTarget::VertexExpress { host, api_key } => {
            let uri = format!("{host}/v1/publishers/google/models/{id}:countTokens");
            count_vertex_gemini_url(&Http::default(), Some(&api_key), &uri, request)
                .await
                .map(Some)
        }
        ResolvedGeminiTarget::VertexOAuth {
            host,
            project,
            http,
        } => {
            let uri = format!(
                "{host}/v1/projects/{project}/locations/{}/publishers/google/models/{id}:countTokens",
                vertex::DEFAULT_LOCATION
            );
            count_vertex_gemini_url(&http, None, &uri, request)
                .await
                .map(Some)
        }
        ResolvedGeminiTarget::GenerativeLanguage {
            base_url,
            api_key,
            http,
        } => {
            let root = base_url.trim_end_matches('/');
            let uri = format!("{root}/v1beta/models/{id}:countTokens");
            count_gemini_developer_url(&http, api_key.as_deref(), &uri, id, request)
                .await
                .map(Some)
        }
    }
}

async fn count_vertex_gemini_url(
    http: &Http,
    api_key: Option<&str>,
    uri: &str,
    request: &TokenCountRequest<'_>,
) -> Result<u64> {
    let body = gemini_count_body(request, true);
    match post_json(http, uri, api_key, &[], &body).await {
        Ok(json) => parse_total_tokens(&json),
        Err(err) if request.response_schema.is_some() && is_http_400(&err) => {
            // Some Vertex AI endpoints reject `generationConfig` inside `:countTokens`.
            // Retry with `contents` + `systemInstruction` and add schema overhead.
            let fallback = gemini_count_body(request, false);
            let json = post_json(http, uri, api_key, &[], &fallback).await?;
            let base = parse_total_tokens(&json)?;
            let schema_tokens = request
                .response_schema
                .map_or(0, |s| (s.to_string().len() as u64).div_ceil(4));
            Ok(base.saturating_add(schema_tokens))
        }
        Err(err) => Err(err),
    }
}

async fn count_gemini_developer_url(
    http: &Http,
    api_key: Option<&str>,
    uri: &str,
    model_id: &str,
    request: &TokenCountRequest<'_>,
) -> Result<u64> {
    let inner = gemini_count_body(request, true);
    let mut gcr = inner.as_object().cloned().unwrap_or_default();
    gcr.insert("model".to_owned(), json!(format!("models/{model_id}")));
    let wrapped = json!({ "generateContentRequest": Value::Object(gcr) });
    match post_json(http, uri, api_key, &[], &wrapped).await {
        Ok(json) => parse_total_tokens(&json),
        Err(err) if is_http_400(&err) => {
            let contents = gemini_contents(request.history, request.user);
            let simple = json!({ "contents": contents });
            let json = post_json(http, uri, api_key, &[], &simple).await?;
            let base = parse_total_tokens(&json)?;
            let extra_sys = (request.system.len() as u64).div_ceil(4);
            let extra_schema = request
                .response_schema
                .map_or(0, |s| (s.to_string().len() as u64).div_ceil(4));
            Ok(base.saturating_add(extra_sys).saturating_add(extra_schema))
        }
        Err(err) => Err(err),
    }
}

async fn count_vertex_claude_url(
    http: &Http,
    uri: &str,
    model_id: &str,
    request: &TokenCountRequest<'_>,
) -> Result<u64> {
    let model_name = vertex_claude_count_id(model_id);
    let body = anthropic_count_body(model_name, request, Some(VERTEX_ANTHROPIC_VERSION));
    match post_json(http, uri, None, &[], &body).await {
        Ok(json) => parse_input_tokens(&json),
        Err(err) if is_http_400(&err) => {
            // Fallback in case a regional count-tokens endpoint omits `anthropic_version`.
            let fallback = anthropic_count_body(model_name, request, None);
            let json = post_json(http, uri, None, &[], &fallback).await?;
            parse_input_tokens(&json)
        }
        Err(err) => Err(err),
    }
}

async fn count_anthropic_direct(
    base_url: &str,
    api_key: &str,
    model_id: &str,
    request: &TokenCountRequest<'_>,
) -> Result<u64> {
    let root = base_url.trim_end_matches('/');
    let uri = if root.ends_with("/v1") {
        format!("{root}/messages/count_tokens")
    } else {
        format!("{root}/v1/messages/count_tokens")
    };
    let body = anthropic_count_body(model_id, request, None);
    let headers = [
        ("x-api-key", api_key),
        ("anthropic-version", ANTHROPIC_API_VERSION),
    ];
    let json = post_json(&Http::default(), &uri, None, &headers, &body).await?;
    parse_input_tokens(&json)
}

async fn count_openai_direct(
    base_url: &str,
    api_key: &str,
    model_id: &str,
    request: &TokenCountRequest<'_>,
) -> Result<u64> {
    let root = base_url.trim_end_matches('/');
    let uri = if root.ends_with("/v1") {
        format!("{root}/responses/input_tokens")
    } else {
        format!("{root}/v1/responses/input_tokens")
    };
    let body = openai_count_body(model_id, request);
    let auth = format!("Bearer {api_key}");
    let headers = [("authorization", auth.as_str())];
    let json = post_json(&Http::default(), &uri, None, &headers, &body).await?;
    parse_input_tokens(&json)
}

fn gemini_count_body(request: &TokenCountRequest<'_>, include_schema: bool) -> Value {
    let mut map = Map::new();
    map.insert(
        "contents".to_owned(),
        Value::Array(gemini_contents(request.history, request.user)),
    );
    if !request.system.trim().is_empty() {
        map.insert(
            "systemInstruction".to_owned(),
            json!({
                "role": "user",
                "parts": [{ "text": request.system }]
            }),
        );
    }
    if include_schema && let Some(schema) = request.response_schema {
        map.insert(
            "generationConfig".to_owned(),
            json!({
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            }),
        );
    }
    Value::Object(map)
}

fn gemini_contents(history: &[Message], user: &Message) -> Vec<Value> {
    let mut out = Vec::with_capacity(history.len() + 1);
    for msg in history.iter().chain(std::iter::once(user)) {
        match msg {
            Message::System { .. } => {}
            Message::User { content } => {
                let parts = user_parts_gemini(content);
                if !parts.is_empty() {
                    out.push(json!({ "role": "user", "parts": parts }));
                }
            }
            Message::Assistant(turn) => {
                let text = assistant_text(&turn.content);
                if !text.is_empty() {
                    out.push(json!({ "role": "model", "parts": [{ "text": text }] }));
                }
            }
        }
    }
    out
}

fn user_parts_gemini(content: &[UserContent]) -> Vec<Value> {
    let mut parts = Vec::with_capacity(content.len());
    for part in content {
        match part {
            UserContent::Text(text) => parts.push(json!({ "text": text.text })),
            UserContent::Image(image) => {
                if let Some((mime, data)) = image_base64(image) {
                    parts.push(json!({
                        "inlineData": { "mimeType": mime, "data": data }
                    }));
                }
            }
            _ => {}
        }
    }
    parts
}

fn anthropic_count_body(
    model_id: &str,
    request: &TokenCountRequest<'_>,
    anthropic_version: Option<&str>,
) -> Value {
    let mut messages = Vec::with_capacity(request.history.len() + 1);
    for msg in request.history.iter().chain(std::iter::once(request.user)) {
        match msg {
            Message::System { .. } => {}
            Message::User { content } => {
                let blocks = user_blocks_anthropic(content);
                if !blocks.is_empty() {
                    messages.push(json!({ "role": "user", "content": blocks }));
                }
            }
            Message::Assistant(turn) => {
                let text = assistant_text(&turn.content);
                if !text.is_empty() {
                    messages.push(json!({ "role": "assistant", "content": text }));
                }
            }
        }
    }
    let mut map = Map::new();
    map.insert("model".to_owned(), json!(model_id));
    if let Some(version) = anthropic_version {
        map.insert("anthropic_version".to_owned(), json!(version));
    }
    if !request.system.trim().is_empty() {
        map.insert("system".to_owned(), json!(request.system));
    }
    map.insert("messages".to_owned(), Value::Array(messages));
    Value::Object(map)
}

fn user_blocks_anthropic(content: &[UserContent]) -> Vec<Value> {
    let mut blocks = Vec::with_capacity(content.len());
    for part in content {
        match part {
            UserContent::Text(text) => {
                blocks.push(json!({ "type": "text", "text": text.text }));
            }
            UserContent::Image(image) => {
                if let Some((mime, data)) = image_base64(image) {
                    blocks.push(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": data,
                        }
                    }));
                }
            }
            _ => {}
        }
    }
    blocks
}

fn openai_count_body(model_id: &str, request: &TokenCountRequest<'_>) -> Value {
    let mut input = Vec::with_capacity(request.history.len() + 1);
    for msg in request.history.iter().chain(std::iter::once(request.user)) {
        match msg {
            Message::System { .. } => {}
            Message::User { content } => {
                let mut items = Vec::with_capacity(content.len());
                for part in content {
                    match part {
                        UserContent::Text(text) => {
                            items.push(json!({ "type": "input_text", "text": text.text }));
                        }
                        UserContent::Image(image) => {
                            if let Some((mime, data)) = image_base64(image) {
                                items.push(json!({
                                    "type": "input_image",
                                    "image_url": format!("data:{mime};base64,{data}"),
                                    "detail": "high",
                                }));
                            }
                        }
                        _ => {}
                    }
                }
                if !items.is_empty() {
                    input.push(json!({ "role": "user", "content": items }));
                }
            }
            Message::Assistant(turn) => {
                let text = assistant_text(&turn.content);
                if !text.is_empty() {
                    input.push(json!({
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": text }]
                    }));
                }
            }
        }
    }
    let mut map = Map::new();
    map.insert("model".to_owned(), json!(model_id));
    if !request.system.trim().is_empty() {
        map.insert("instructions".to_owned(), json!(request.system));
    }
    map.insert("input".to_owned(), Value::Array(input));
    Value::Object(map)
}

fn assistant_text(content: &[AssistantContent]) -> String {
    let mut out = String::new();
    for block in content {
        if let AssistantContent::Text(text) = block {
            out.push_str(&text.text);
        }
    }
    out
}

fn image_base64(image: &Image) -> Option<(&'static str, &str)> {
    let DocumentSourceKind::Base64(data) = &image.data else {
        return None;
    };
    let mime = match image.media_type {
        Some(ImageMediaType::PNG) => "image/png",
        Some(ImageMediaType::WEBP) => "image/webp",
        Some(ImageMediaType::GIF) => "image/gif",
        _ => "image/jpeg",
    };
    Some((mime, data.as_str()))
}

#[derive(Debug)]
struct HttpStatusError {
    status: StatusCode,
    body: String,
}

impl std::fmt::Display for HttpStatusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "token count HTTP {}: {}", self.status, self.body)
    }
}

impl std::error::Error for HttpStatusError {}

fn is_http_400(err: &anyhow::Error) -> bool {
    err.downcast_ref::<HttpStatusError>()
        .is_some_and(|e| e.status == StatusCode::BAD_REQUEST)
}

async fn post_json(
    http: &Http,
    uri: &str,
    goog_api_key: Option<&str>,
    extra_headers: &[(&str, &str)],
    body: &Value,
) -> Result<Value> {
    let client = reqwest()?;
    let mut builder = http::Request::post(uri).header(CONTENT_TYPE, "application/json");
    if let Some(key) = goog_api_key {
        builder = builder.header("x-goog-api-key", key);
    }
    for &(name, value) in extra_headers {
        builder = builder.header(name, value);
    }
    let (parts, ()) = builder.body(())?.into_parts();
    let parts = http
        .authorized(parts)
        .await
        .map_err(|err| anyhow!("couldn't authorize token count request: {err}"))?;
    let bytes = serde_json::to_vec(body)?;
    let response = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .body(bytes)
        .timeout(COUNT_TIMEOUT)
        .send()
        .await
        .context("token count request failed")?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(HttpStatusError { status, body: text }.into());
    }
    serde_json::from_str(&text).context("token count response is not valid JSON")
}

fn parse_total_tokens(json: &Value) -> Result<u64> {
    json.get("totalTokens")
        .or_else(|| json.get("total_tokens"))
        .and_then(Value::as_u64)
        .context("token count response missing `totalTokens`")
}

fn parse_input_tokens(json: &Value) -> Result<u64> {
    json.get("input_tokens")
        .or_else(|| json.get("inputTokens"))
        .and_then(Value::as_u64)
        .context("token count response missing `input_tokens`")
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpListener,
    };

    use super::*;

    async fn spawn_capture_server(
        reply_body: &'static str,
    ) -> (String, Arc<Mutex<Vec<(String, Value)>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&captured);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let sink = Arc::clone(&sink);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        let n = stream.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let header_str = String::from_utf8_lossy(&buf[..pos]);
                            let content_len = header_str
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    k.eq_ignore_ascii_case("content-length")
                                        .then(|| v.trim().parse::<usize>().ok())
                                        .flatten()
                                })
                                .unwrap_or(0);
                            if buf.len() >= pos + 4 + content_len {
                                break;
                            }
                        }
                    }
                    let raw = String::from_utf8_lossy(&buf);
                    let path = raw
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or_default()
                        .to_owned();
                    let body = raw
                        .split_once("\r\n\r\n")
                        .map(|(_, b)| b)
                        .unwrap_or_default();
                    let parsed: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                    sink.lock().unwrap().push((path, parsed));
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply_body}",
                        reply_body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });
        (format!("http://{addr}"), captured)
    }

    fn sample_request() -> (Vec<Message>, Message, Value) {
        let history = vec![
            Message::user(r#"{"01": "猫"}"#),
            Message::assistant(r#"{"01": "Cat"}"#),
        ];
        let user = Message::from(vec![
            UserContent::text("Page 1:"),
            UserContent::Image(Image {
                data: DocumentSourceKind::Base64("AAAA".to_owned()),
                media_type: Some(ImageMediaType::JPEG),
                detail: None,
                native: None,
            }),
            UserContent::text(r#"{"p1_1": "犬"}"#),
        ]);
        let schema = json!({
            "type": "object",
            "properties": { "p1_1": { "type": "string" } },
            "required": ["p1_1"],
            "additionalProperties": false
        });
        (history, user, schema)
    }

    #[tokio::test]
    async fn vertex_gemini_count_tokens_sends_contents_system_and_schema() {
        let (base, captured) = spawn_capture_server(r#"{"totalTokens": 1245}"#).await;
        let (history, user, schema) = sample_request();
        let req = TokenCountRequest {
            system: "Translate manga.",
            history: &history,
            user: &user,
            response_schema: Some(&schema),
        };
        let uri = format!(
            "{base}/v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash:countTokens"
        );
        let count = count_vertex_gemini_url(&Http::default(), None, &uri, &req)
            .await
            .unwrap();
        assert_eq!(count, 1245);
        let calls = captured.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].0.ends_with(":countTokens"));
        assert_eq!(calls[0].1["contents"].as_array().unwrap().len(), 3);
        assert_eq!(
            calls[0].1["systemInstruction"]["parts"][0]["text"],
            "Translate manga."
        );
        assert_eq!(
            calls[0].1["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert_eq!(calls[0].1["generationConfig"]["responseJsonSchema"], schema);
    }

    #[tokio::test]
    async fn vertex_claude_count_tokens_uses_raw_predict_and_strips_model_tag() {
        let (base, captured) = spawn_capture_server(r#"{"input_tokens": 1680}"#).await;
        let (history, user, _) = sample_request();
        let req = TokenCountRequest {
            system: "Translate manga.",
            history: &history,
            user: &user,
            response_schema: None,
        };
        let uri = format!(
            "{base}/v1/projects/p/locations/us-east5/publishers/anthropic/models/count-tokens:rawPredict"
        );
        let count =
            count_vertex_claude_url(&Http::default(), &uri, "claude-sonnet-4-6@default", &req)
                .await
                .unwrap();
        assert_eq!(count, 1680);
        let calls = captured.lock().unwrap();
        assert_eq!(calls[0].1["model"], "claude-sonnet-4-6");
        assert_eq!(calls[0].1["anthropic_version"], VERTEX_ANTHROPIC_VERSION);
        assert_eq!(calls[0].1["system"], "Translate manga.");
        assert_eq!(calls[0].1["messages"].as_array().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn gemini_developer_api_wraps_generate_content_request() {
        let (base, captured) = spawn_capture_server(r#"{"totalTokens": 990}"#).await;
        let (history, user, schema) = sample_request();
        let req = TokenCountRequest {
            system: "Translate manga.",
            history: &history,
            user: &user,
            response_schema: Some(&schema),
        };
        let uri = format!("{base}/v1beta/models/gemini-2.5-flash:countTokens");
        let count = count_gemini_developer_url(
            &Http::default(),
            Some("test-key"),
            &uri,
            "gemini-2.5-flash",
            &req,
        )
        .await
        .unwrap();
        assert_eq!(count, 990);
        let calls = captured.lock().unwrap();
        assert_eq!(
            calls[0].1["generateContentRequest"]["model"],
            "models/gemini-2.5-flash"
        );
        assert_eq!(
            calls[0].1["generateContentRequest"]["contents"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }

    #[tokio::test]
    async fn anthropic_and_openai_direct_count_tokens_match_official_endpoints() {
        let (anth_base, anth_cap) = spawn_capture_server(r#"{"input_tokens": 512}"#).await;
        let (oai_base, oai_cap) =
            spawn_capture_server(r#"{"object":"response.input_tokens","input_tokens":640}"#).await;
        let (history, user, _) = sample_request();
        let req = TokenCountRequest {
            system: "Translate manga.",
            history: &history,
            user: &user,
            response_schema: None,
        };
        assert_eq!(
            count_anthropic_direct(&anth_base, "sk-ant", "claude-sonnet-4-6", &req)
                .await
                .unwrap(),
            512
        );
        assert_eq!(anth_cap.lock().unwrap()[0].0, "/v1/messages/count_tokens");

        assert_eq!(
            count_openai_direct(&oai_base, "sk-oai", "gpt-5", &req)
                .await
                .unwrap(),
            640
        );
        assert_eq!(oai_cap.lock().unwrap()[0].0, "/v1/responses/input_tokens");
    }
}

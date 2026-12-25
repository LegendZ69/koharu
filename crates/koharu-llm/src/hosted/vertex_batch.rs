//! Google Cloud Vertex AI asynchronous Batch Inference (`batchPredictionJobs`)
//! over Cloud Storage JSONL, following official GCP Vertex AI documentation:
//! - Gemini: `/gemini/platform/models/consumption-options/batch-inference/new-job-from-cloud-storage`
//! - Anthropic Claude: `/gemini/platform/models/partner-models/claude/batch`
//! - OpenAI-compatible MaaS: `/gemini/platform/models/maas/capabilities/batch-prediction`

use std::{
    collections::HashMap,
    future::Future,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, anyhow, bail};
use http::{StatusCode, header::CONTENT_TYPE};
use rig_core::completion::{Effort, Reasoning, Usage};
use serde_json::{Map, Value, json};

use super::{
    Http, endpoint,
    google_auth::{Bearer, GoogleCredential, OAuthIdentity, load_credential},
    reqwest,
    vertex::{
        self, DEFAULT_LOCATION, RouteKind, VERTEX_ANTHROPIC_VERSION, endpoint_with_project,
        host_of, location_of, project_of, route_kind, vertex_claude_id,
    },
};
use crate::{
    batch_policy::{is_gemini_3, is_gemini_4},
    model::{GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES, GenerationSettings, SafetyFilter},
};

const STORAGE_HOST: &str = "https://storage.googleapis.com";
/// Official Vertex AI Batch Inference limits (`consumption-options/batch-inference`).
pub const MAX_BATCH_REQUESTS: usize = 200_000;
pub const MAX_BATCH_INPUT_BYTES: usize = 1_000_000_000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const CANCEL_TIMEOUT: Duration = Duration::from_secs(10);

/// One page (or request unit) submitted as a single JSONL line to Vertex AI
/// Batch Inference.
#[derive(Clone, Debug)]
pub struct VertexBatchItem {
    /// Stable identifier (e.g. `"page-0"`).
    pub id: String,
    /// Ordered JSON keys expected in this item's response.
    pub keys: Vec<String>,
    /// System prompt text.
    pub system: String,
    /// User JSON payload text (`{"p0001_01": "..."}`).
    pub prompt: String,
    /// Optional base64-encoded JPEG image when vision is enabled.
    pub image_base64: Option<String>,
    /// Optional JSON response schema (included natively on Gemini when within
    /// `GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES`).
    pub response_schema: Option<Value>,
}

/// Configuration options shared across all items in a Vertex AI batch job.
#[derive(Clone, Debug)]
pub struct VertexBatchOptions {
    pub model_reference: String,
    pub reasoning: Option<Reasoning>,
    pub generation: GenerationSettings,
    pub safety_filter: SafetyFilter,
    pub max_output_tokens: Option<u64>,
}

/// Progress update emitted while a Vertex AI batch job is uploaded/polled.
#[derive(Clone, Debug)]
pub struct VertexBatchProgress {
    pub job_name: String,
    pub state: String,
    pub completed: u64,
    pub failed: u64,
    pub total: u64,
    pub poll_wait: Duration,
}

/// Outcome of a single JSONL row returned by Vertex AI Batch Inference.
#[derive(Clone, Debug)]
pub enum VertexBatchItemOutcome {
    Ok { text: String, usage: Usage },
    Failed(String),
}

/// Outcome of running a Vertex AI Batch Inference job to completion (or stop).
#[derive(Debug)]
pub enum VertexBatchRunResult {
    Completed {
        job_name: String,
        outcomes: Vec<VertexBatchItemOutcome>,
    },
    Cancelled {
        job_name: String,
    },
}

/// Parses a user-supplied Cloud Storage bucket or prefix such as
/// `gs://my-bucket`, `gs://my-bucket/koharu`, or `my-bucket/koharu` into
/// `(bucket, prefix_without_leading_or_trailing_slash)`.
pub fn parse_gcs_bucket(raw: &str) -> Result<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!(
            "Vertex AI Batch Inference requires a Cloud Storage bucket (set Batch GCS bucket in Settings → Providers → Google Vertex AI, e.g. `gs://my-bucket`)"
        );
    }
    let without_scheme = trimmed
        .strip_prefix("gs://")
        .or_else(|| trimmed.strip_prefix("GS://"))
        .unwrap_or(trimmed)
        .trim_matches('/');
    let (bucket, prefix) = match without_scheme.split_once('/') {
        Some((bucket, prefix)) => (bucket.trim(), prefix.trim_matches('/')),
        None => (without_scheme, ""),
    };
    if bucket.is_empty() || bucket.chars().any(char::is_whitespace) {
        bail!(
            "Invalid Cloud Storage bucket `{raw}` (expected `gs://bucket-name` or `gs://bucket-name/prefix`)"
        );
    }
    Ok((bucket.to_owned(), prefix.to_owned()))
}

/// Submits `items` as one Vertex AI Batch Inference job over Cloud Storage,
/// polls until completion (cancelling the remote job if `cancel` resolves),
/// downloads the output JSONL shards, and correlates each result back to its
/// input item.
pub async fn run_vertex_batch<F, C>(
    options: &VertexBatchOptions,
    items: &[VertexBatchItem],
    on_progress: F,
    cancel: C,
) -> Result<VertexBatchRunResult>
where
    F: FnMut(VertexBatchProgress) + Send,
    C: Future<Output = ()> + Send,
{
    if items.is_empty() {
        return Ok(VertexBatchRunResult::Completed {
            job_name: String::new(),
            outcomes: Vec::new(),
        });
    }
    if items.len() > MAX_BATCH_REQUESTS {
        bail!(
            "Vertex AI Batch Inference supports at most {MAX_BATCH_REQUESTS} requests per job (got {})",
            items.len()
        );
    }
    let (vendor, model_id) = options
        .model_reference
        .split_once('/')
        .with_context(|| format!("invalid model reference `{}`", options.model_reference))?;
    if vendor != vertex::PROVIDER_NAME {
        bail!(
            "Vertex AI Batch Inference requires a Google Vertex AI model (`vertexai/...`), not `{}`",
            options.model_reference
        );
    }
    let kind = route_kind(model_id).with_context(|| {
        format!(
            "Vertex AI model `{model_id}` is not a supported Gemini, Claude, or MaaS batch model"
        )
    })?;
    if kind == RouteKind::OpenAiMaas && !supports_maas_batch(model_id) {
        bail!(
            "Vertex AI model `{model_id}` does not support asynchronous Batch Prediction per official Vertex AI docs (uses real-time Pay-Go)"
        );
    }
    let credential = load_credential(vertex::PROVIDER_NAME)
        .await?
        .context("Vertex AI has no service account or Google sign-in configured")?;
    let identity = match credential {
        GoogleCredential::ApiKey(_) => {
            bail!(
                "Vertex AI Batch Inference requires a service account JSON or Google sign-in (Express Mode API keys do not support Cloud Storage batch jobs)"
            );
        }
        GoogleCredential::ServiceAccount(sa) => OAuthIdentity::ServiceAccount(sa),
        GoogleCredential::AuthorizedUser(user) => OAuthIdentity::AuthorizedUser(user),
    };
    let raw_endpoint = endpoint(vertex::PROVIDER_NAME)?;
    let resolved = endpoint_with_project(
        &match &identity {
            OAuthIdentity::ServiceAccount(sa) => GoogleCredential::ServiceAccount(sa.clone()),
            OAuthIdentity::AuthorizedUser(u) => GoogleCredential::AuthorizedUser(u.clone()),
        },
        raw_endpoint.as_ref(),
    )
    .await;
    let ep = resolved.as_ref();
    let project = project_of(ep, &identity)?;
    let location = location_of(ep);
    validate_batch_location(kind, &location)?;
    let bucket_raw = ep
        .and_then(|e| e.batch_bucket.as_deref())
        .unwrap_or_default();
    let (bucket, bucket_prefix) = parse_gcs_bucket(bucket_raw)?;
    let base_override = ep
        .and_then(|e| e.base_url.as_ref())
        .map(|u| u.as_str().trim_end_matches('/'));
    let vertex_host = host_of(&location, base_override);
    let http = Http::signed_in(Bearer::new(identity, Some(project.clone())));

    run_vertex_batch_with_hosts(
        &http,
        &vertex_host,
        STORAGE_HOST,
        &project,
        &location,
        &bucket,
        &bucket_prefix,
        kind,
        model_id,
        options,
        items,
        Duration::from_secs(5),
        Duration::from_secs(30),
        on_progress,
        cancel,
    )
    .await
}

/// Runs Vertex AI Batch Prediction using an already-authorized OAuth `Http`
/// client (used when `gcp.gemini` routes through Vertex AI OAuth).
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_vertex_batch_with_http<F, C>(
    http: &Http,
    vertex_host: &str,
    project: &str,
    location: &str,
    bucket_raw: &str,
    kind: RouteKind,
    model_id: &str,
    options: &VertexBatchOptions,
    items: &[VertexBatchItem],
    on_progress: F,
    cancel: C,
) -> Result<VertexBatchRunResult>
where
    F: FnMut(VertexBatchProgress) + Send,
    C: Future<Output = ()> + Send,
{
    validate_batch_location(kind, location)?;
    let (bucket, bucket_prefix) = parse_gcs_bucket(bucket_raw)?;
    run_vertex_batch_with_hosts(
        http,
        vertex_host,
        STORAGE_HOST,
        project,
        location,
        &bucket,
        &bucket_prefix,
        kind,
        model_id,
        options,
        items,
        Duration::from_secs(5),
        Duration::from_secs(30),
        on_progress,
        cancel,
    )
    .await
}

/// Whether an OpenAI-compatible Vertex AI Model Garden MaaS model supports
/// asynchronous Batch Prediction per official Vertex AI documentation
/// (`/gemini/platform/models/maas/capabilities/batch-prediction` and official
/// model cards): currently OpenAI `gpt-oss 120B` (`openai/gpt-oss-120b-maas`)
/// and Meta Llama (`meta/llama-*`). Other MaaS models (such as DeepSeek V4.1
/// Flash, Gemma 4, GLM 5.2, and Grok) only support real-time Pay-Go endpoints.
pub(super) fn supports_maas_batch(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.starts_with("meta/llama-") || lower.starts_with("openai/gpt-oss-120b")
}

/// Whether `location` is empty, `global`, or a multi-region (`us`, `eu`), which
/// Vertex AI disallows for Claude and open-model MaaS Batch Prediction.
pub(super) fn is_global_or_multi_region(location: &str) -> bool {
    let loc = location.trim();
    loc.is_empty()
        || loc.eq_ignore_ascii_case(DEFAULT_LOCATION)
        || loc.eq_ignore_ascii_case("us")
        || loc.eq_ignore_ascii_case("eu")
}

fn validate_batch_location(kind: RouteKind, location: &str) -> Result<()> {
    let is_global_or_multi = is_global_or_multi_region(location);
    match kind {
        RouteKind::Gemini => Ok(()),
        RouteKind::Anthropic if is_global_or_multi => {
            bail!(
                "Vertex AI Claude Batch Inference requires a single-region location (such as `us-east5`, `europe-west1`, or `asia-southeast1`); `{location}` is not supported per official Vertex AI docs"
            )
        }
        RouteKind::OpenAiMaas if is_global_or_multi => {
            bail!(
                "Vertex AI open-model Batch Inference requires a single-region location (such as `us-central1` for gpt-oss 120B or `us-east5` for Llama 4); `{location}` is not supported per official Vertex AI docs"
            )
        }
        RouteKind::Anthropic | RouteKind::OpenAiMaas => Ok(()),
    }
}

fn publisher_model_path(kind: RouteKind, model_id: &str) -> Result<String> {
    match kind {
        RouteKind::Gemini => Ok(format!("publishers/google/models/{model_id}")),
        RouteKind::Anthropic => Ok(format!(
            "publishers/anthropic/models/{}",
            vertex_claude_id(model_id)
        )),
        RouteKind::OpenAiMaas => {
            let (publisher, model) = model_id
                .split_once('/')
                .with_context(|| format!("expected `publisher/model`, got `{model_id}`"))?;
            Ok(format!("publishers/{publisher}/models/{model}"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_vertex_batch_with_hosts<F, C>(
    http: &Http,
    vertex_host: &str,
    storage_host: &str,
    project: &str,
    location: &str,
    bucket: &str,
    bucket_prefix: &str,
    kind: RouteKind,
    model_id: &str,
    options: &VertexBatchOptions,
    items: &[VertexBatchItem],
    initial_poll: Duration,
    max_poll: Duration,
    mut on_progress: F,
    cancel: C,
) -> Result<VertexBatchRunResult>
where
    F: FnMut(VertexBatchProgress) + Send,
    C: Future<Output = ()> + Send,
{
    let jsonl = build_input_jsonl(kind, model_id, options, items)?;
    if jsonl.len() > MAX_BATCH_INPUT_BYTES {
        bail!(
            "Vertex AI Batch Inference JSONL input exceeds the 1 GB Cloud Storage limit ({} bytes)",
            jsonl.len()
        );
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let run_dir = if bucket_prefix.is_empty() {
        format!("koharu-batch/{stamp}")
    } else {
        format!("{bucket_prefix}/koharu-batch/{stamp}")
    };
    let input_object = format!("{run_dir}/input.jsonl");
    let input_uri = format!("gs://{bucket}/{input_object}");
    let output_uri_prefix = format!("gs://{bucket}/{run_dir}/output");

    upload_gcs_object(http, storage_host, bucket, &input_object, jsonl).await?;

    let model_path = publisher_model_path(kind, model_id)?;
    let create_url = format!(
        "{}/v1/projects/{project}/locations/{location}/batchPredictionJobs",
        vertex_host.trim_end_matches('/')
    );
    let create_body = json!({
        "displayName": format!("koharu-translate-{stamp}"),
        "model": model_path,
        "inputConfig": {
            "instancesFormat": "jsonl",
            "gcsSource": {
                "uris": [input_uri],
            }
        },
        "outputConfig": {
            "predictionsFormat": "jsonl",
            "gcsDestination": {
                "outputUriPrefix": output_uri_prefix,
            }
        }
    });
    let created = send_json(http, http::Method::POST, &create_url, Some(&create_body)).await?;
    let job_name = created
        .get("name")
        .and_then(Value::as_str)
        .context("Vertex AI batchPredictionJobs response missing `name`")?
        .to_owned();
    let get_url = format!("{}/v1/{job_name}", vertex_host.trim_end_matches('/'));
    let cancel_url = format!("{}/v1/{job_name}:cancel", vertex_host.trim_end_matches('/'));

    let mut cancel = std::pin::pin!(cancel);
    let mut poll_delay = initial_poll;
    let mut job = created;

    loop {
        let state = job
            .get("state")
            .and_then(Value::as_str)
            .unwrap_or("JOB_STATE_UNSPECIFIED")
            .to_owned();
        let (completed, failed) = completion_stats(&job);
        let total = items.len() as u64;

        match state.as_str() {
            "JOB_STATE_SUCCEEDED" | "JOB_STATE_PARTIALLY_SUCCEEDED" => break,
            "JOB_STATE_FAILED" | "JOB_STATE_EXPIRED" => {
                let detail = job
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Vertex AI batch error");
                bail!("Vertex AI batch job `{job_name}` ended with {state}: {detail}");
            }
            "JOB_STATE_CANCELLED" => {
                return Ok(VertexBatchRunResult::Cancelled { job_name });
            }
            _ => {}
        }

        on_progress(VertexBatchProgress {
            job_name: job_name.clone(),
            state,
            completed,
            failed,
            total,
            poll_wait: poll_delay,
        });

        tokio::select! {
            () = &mut cancel => {
                let _ = cancel_batch_job(http, &cancel_url).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name });
            }
            () = tokio::time::sleep(poll_delay) => {}
        }
        poll_delay = (poll_delay * 2).min(max_poll);
        job = tokio::select! {
            () = &mut cancel => {
                let _ = cancel_batch_job(http, &cancel_url).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name });
            }
            res = send_json(http, http::Method::GET, &get_url, None) => res?,
        };
    }

    let output_dir = job
        .pointer("/outputInfo/gcsOutputDirectory")
        .and_then(Value::as_str)
        .unwrap_or(&output_uri_prefix);
    let (out_bucket, out_prefix) = parse_gcs_bucket(output_dir)?;
    let output_objects = list_gcs_objects(http, storage_host, &out_bucket, &out_prefix).await?;
    let jsonl_objects: Vec<String> = output_objects
        .into_iter()
        .filter(|name| name.ends_with(".jsonl"))
        .collect();
    if jsonl_objects.is_empty() {
        bail!(
            "Vertex AI batch job `{job_name}` succeeded but produced no `.jsonl` output in `{output_dir}`"
        );
    }

    let mut raw_lines = Vec::new();
    for object in jsonl_objects {
        let content = download_gcs_object(http, storage_host, &out_bucket, &object).await?;
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                raw_lines.push(trimmed.to_owned());
            }
        }
    }

    let outcomes = parse_output_jsonl(kind, items, &raw_lines)?;
    Ok(VertexBatchRunResult::Completed { job_name, outcomes })
}

fn completion_stats(job: &Value) -> (u64, u64) {
    let stats = job.get("completionStats");
    let parse_u64 = |key: &str| -> u64 {
        stats
            .and_then(|s| s.get(key))
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
            })
            .unwrap_or(0)
    };
    (parse_u64("successfulCount"), parse_u64("failedCount"))
}

fn build_input_jsonl(
    kind: RouteKind,
    model_id: &str,
    options: &VertexBatchOptions,
    items: &[VertexBatchItem],
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for item in items {
        let line = match kind {
            RouteKind::Gemini => build_gemini_batch_line(model_id, options, item),
            RouteKind::Anthropic => build_claude_batch_line(options, item),
            RouteKind::OpenAiMaas => build_maas_batch_line(model_id, options, item),
        };
        serde_json::to_writer(&mut out, &line)?;
        out.push(b'\n');
    }
    Ok(out)
}

/// Builds the inner Gemini `GenerateContentRequest` JSON shared by Vertex AI
/// Batch Prediction JSONL lines and Gemini Developer API `:batchGenerateContent`.
pub(super) fn build_gemini_request_body(
    model_id: &str,
    options: &VertexBatchOptions,
    item: &VertexBatchItem,
) -> Value {
    let mut parts = Vec::new();
    if let Some(img) = item.image_base64.as_deref() {
        parts.push(json!({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": img,
            }
        }));
    }
    parts.push(json!({ "text": item.prompt }));

    let mut gen_cfg = Map::new();
    gen_cfg.insert("responseMimeType".to_owned(), json!("application/json"));
    if let Some(schema) = &item.response_schema
        && item.keys.len() <= GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES
    {
        gen_cfg.insert("responseJsonSchema".to_owned(), schema.clone());
    }
    if let Some(max_out) = options
        .generation
        .max_tokens
        .filter(|&n| n > 0)
        .map(u64::from)
        .map(|per_page| match options.max_output_tokens {
            Some(cap) => per_page.min(cap),
            None => per_page,
        })
    {
        gen_cfg.insert("maxOutputTokens".to_owned(), json!(max_out));
    }

    // Per official Vertex AI docs (`content-generation-parameters`), Gemini 3.6+
    // and Gemini 4 ignore sampling overrides (`temperature`, `topP`, `topK`).
    let sampling_supported = !is_gemini_4(model_id) && !is_gemini_36_plus(model_id);
    if sampling_supported {
        if let Some(temp) = options.generation.temperature {
            gen_cfg.insert("temperature".to_owned(), json!(temp));
        }
        if let Some(top_p) = options.generation.top_p {
            gen_cfg.insert("topP".to_owned(), json!(top_p));
        }
        if let Some(top_k) = options.generation.top_k {
            gen_cfg.insert("topK".to_owned(), json!(top_k));
        }
    }

    if let Some(thinking) = gemini_thinking_config(model_id, options.reasoning) {
        gen_cfg.insert("thinkingConfig".to_owned(), thinking);
    }

    let mut req = Map::new();
    req.insert(
        "contents".to_owned(),
        json!([{ "role": "user", "parts": parts }]),
    );
    if !item.system.trim().is_empty() {
        req.insert(
            "systemInstruction".to_owned(),
            json!({ "role": "user", "parts": [{ "text": item.system }] }),
        );
    }
    req.insert("generationConfig".to_owned(), Value::Object(gen_cfg));
    if let Some(threshold) = gemini_safety_threshold(options.safety_filter) {
        req.insert(
            "safetySettings".to_owned(),
            json!([
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": threshold},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": threshold},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": threshold},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": threshold},
            ]),
        );
    }
    Value::Object(req)
}

fn build_gemini_batch_line(
    model_id: &str,
    options: &VertexBatchOptions,
    item: &VertexBatchItem,
) -> Value {
    json!({ "request": build_gemini_request_body(model_id, options, item) })
}

fn is_gemini_36_plus(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    lower.starts_with("gemini-3.6")
        || lower.starts_with("gemini-3.7")
        || lower.starts_with("gemini-3.8")
        || lower.starts_with("gemini-3.9")
}

fn gemini_thinking_config(model_id: &str, reasoning: Option<Reasoning>) -> Option<Value> {
    let reasoning = reasoning?;
    if is_gemini_4(model_id) || is_gemini_3(model_id) {
        let level = match reasoning {
            Reasoning::Off => return None,
            Reasoning::Effort(Effort::Minimal) => {
                // Gemini 3.8 Flash & Gemini 4 Neon/Carbon/Argon/Hydrogen reject MINIMAL.
                let lower = model_id.to_ascii_lowercase();
                if lower.contains("3.8")
                    || lower.contains("3.7")
                    || lower.contains("3.1-pro")
                    || (is_gemini_4(&lower) && !lower.contains("helium"))
                {
                    "LOW"
                } else {
                    "MINIMAL"
                }
            }
            Reasoning::Effort(Effort::Low) => "LOW",
            Reasoning::Effort(Effort::Medium) => "MEDIUM",
            Reasoning::Effort(Effort::High) => "HIGH",
            Reasoning::Effort(Effort::XHigh) => {
                if is_gemini_4(model_id) {
                    "XHIGH"
                } else {
                    "HIGH"
                }
            }
            _ => "MEDIUM",
        };
        Some(json!({ "thinkingLevel": level }))
    } else {
        let budget = match reasoning {
            Reasoning::Off => 0,
            Reasoning::Effort(Effort::Minimal) => 512,
            Reasoning::Effort(Effort::Low) => 2_048,
            Reasoning::Effort(Effort::Medium) => 8_192,
            Reasoning::Effort(Effort::High | Effort::XHigh) => 24_576,
            _ => 8_192,
        };
        Some(json!({ "thinkingBudget": budget }))
    }
}

fn gemini_safety_threshold(filter: SafetyFilter) -> Option<&'static str> {
    match filter {
        SafetyFilter::Default => None,
        SafetyFilter::Off => Some("BLOCK_NONE"),
        SafetyFilter::BlockOnlyHigh => Some("BLOCK_ONLY_HIGH"),
        SafetyFilter::BlockMediumAndAbove => Some("BLOCK_MEDIUM_AND_ABOVE"),
        SafetyFilter::BlockLowAndAbove => Some("BLOCK_LOW_AND_ABOVE"),
    }
}

fn build_claude_batch_line(options: &VertexBatchOptions, item: &VertexBatchItem) -> Value {
    let mut content = Vec::new();
    if let Some(img) = item.image_base64.as_deref() {
        content.push(json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": img,
            }
        }));
    }
    content.push(json!({ "type": "text", "text": item.prompt }));

    let max_tokens = options
        .generation
        .max_tokens
        .filter(|&n| n > 0)
        .map(u64::from)
        .or(options.max_output_tokens)
        .unwrap_or(8_192)
        .min(options.max_output_tokens.unwrap_or(64_000));

    let mut req = Map::new();
    req.insert(
        "anthropic_version".to_owned(),
        json!(VERTEX_ANTHROPIC_VERSION),
    );
    req.insert("max_tokens".to_owned(), json!(max_tokens));
    if !item.system.trim().is_empty() {
        req.insert("system".to_owned(), json!(item.system));
    }
    if let Some(temp) = options.generation.temperature {
        req.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = options.generation.top_p {
        req.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(top_k) = options.generation.top_k {
        req.insert("top_k".to_owned(), json!(top_k));
    }
    req.insert(
        "messages".to_owned(),
        json!([{ "role": "user", "content": content }]),
    );
    json!({
        "custom_id": item.id,
        "request": Value::Object(req),
    })
}

fn build_maas_batch_line(
    model_id: &str,
    options: &VertexBatchOptions,
    item: &VertexBatchItem,
) -> Value {
    let user_content = match item.image_base64.as_deref() {
        Some(img) => json!([
            {
                "type": "image_url",
                "image_url": { "url": format!("data:image/jpeg;base64,{img}") }
            },
            { "type": "text", "text": item.prompt }
        ]),
        None => json!(item.prompt),
    };
    let mut messages = Vec::new();
    if !item.system.trim().is_empty() {
        messages.push(json!({ "role": "system", "content": item.system }));
    }
    messages.push(json!({ "role": "user", "content": user_content }));

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model_id));
    body.insert("messages".to_owned(), Value::Array(messages));
    if let Some(max_tokens) = options.generation.max_tokens.filter(|&n| n > 0) {
        body.insert("max_tokens".to_owned(), json!(max_tokens));
    }
    if let Some(temp) = options.generation.temperature {
        body.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = options.generation.top_p {
        body.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(reasoning) = options.reasoning {
        let live_catalog = super::catalog::current();
        let spec = rig_core::providers::registry::ProviderId::catalog(vertex::PROVIDER_NAME)
            .and_then(|vendor| super::catalog::lookup_spec(&live_catalog, vendor, model_id));
        if let rig_core::completion::options::Mapping::Send(Value::Object(extra)) =
            vertex::vertex_openai_reasoning(spec.as_ref(), model_id, &reasoning)
        {
            body.extend(extra);
        }
    }
    json!({
        "custom_id": item.id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": Value::Object(body),
    })
}

fn parse_output_jsonl(
    kind: RouteKind,
    items: &[VertexBatchItem],
    lines: &[String],
) -> Result<Vec<VertexBatchItemOutcome>> {
    let mut outcomes: Vec<Option<VertexBatchItemOutcome>> = vec![None; items.len()];
    let by_id: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (item.id.as_str(), idx))
        .collect();
    let by_prompt: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (item.prompt.as_str(), idx))
        .collect();
    let by_first_key: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| item.keys.first().map(|k| (k.as_str(), idx)))
        .collect();

    for (line_idx, raw) in lines.iter().enumerate() {
        let row: Value =
            serde_json::from_str(raw).context("Vertex AI batch output line is not valid JSON")?;
        let target_idx = match_row_index(
            kind,
            &row,
            &by_id,
            &by_prompt,
            &by_first_key,
            line_idx,
            &outcomes,
        );
        let Some(idx) = target_idx else {
            continue;
        };
        outcomes[idx] = Some(extract_row_outcome(kind, &row));
    }

    Ok(outcomes
        .into_iter()
        .enumerate()
        .map(|(idx, outcome)| {
            outcome.unwrap_or_else(|| {
                VertexBatchItemOutcome::Failed(format!(
                    "Vertex AI batch job returned no output for item `{}`",
                    items[idx].id
                ))
            })
        })
        .collect())
}

fn match_row_index(
    kind: RouteKind,
    row: &Value,
    by_id: &HashMap<&str, usize>,
    by_prompt: &HashMap<&str, usize>,
    by_first_key: &HashMap<&str, usize>,
    line_idx: usize,
    outcomes: &[Option<VertexBatchItemOutcome>],
) -> Option<usize> {
    if let Some(custom_id) = row.get("custom_id").and_then(Value::as_str)
        && let Some(&idx) = by_id.get(custom_id)
    {
        return Some(idx);
    }
    if kind == RouteKind::Gemini
        && let Some(parts) = row
            .pointer("/request/contents/0/parts")
            .and_then(Value::as_array)
    {
        for part in parts {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                if let Some(&idx) = by_prompt.get(text)
                    && outcomes[idx].is_none()
                {
                    return Some(idx);
                }
                if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(text)
                    && let Some(first_key) = map.keys().next()
                    && let Some(&idx) = by_first_key.get(first_key.as_str())
                    && outcomes[idx].is_none()
                {
                    return Some(idx);
                }
            }
        }
    }
    if line_idx < outcomes.len() && outcomes[line_idx].is_none() {
        return Some(line_idx);
    }
    outcomes.iter().position(Option::is_none)
}

fn extract_row_outcome(kind: RouteKind, row: &Value) -> VertexBatchItemOutcome {
    if let Some(status) = row.get("status").and_then(Value::as_str)
        && !status.trim().is_empty()
    {
        return VertexBatchItemOutcome::Failed(status.trim().to_owned());
    }
    if let Some(err) = row.get("error")
        && !err.is_null()
    {
        return VertexBatchItemOutcome::Failed(err.to_string());
    }
    let Some(response) = row.get("response") else {
        return VertexBatchItemOutcome::Failed("Vertex AI batch row missing `response`".to_owned());
    };
    match kind {
        RouteKind::Gemini => {
            let text = response
                .pointer("/candidates/0/content/parts")
                .and_then(Value::as_array)
                .map(|parts| {
                    parts
                        .iter()
                        .filter(|p| !p.get("thought").and_then(Value::as_bool).unwrap_or(false))
                        .filter_map(|p| p.get("text").and_then(Value::as_str))
                        .collect::<String>()
                })
                .unwrap_or_default();
            if text.trim().is_empty() {
                let reason = response
                    .pointer("/candidates/0/finishReason")
                    .and_then(Value::as_str)
                    .unwrap_or("empty response");
                return VertexBatchItemOutcome::Failed(format!(
                    "Gemini batch item produced no text ({reason})"
                ));
            }
            let mut usage = Usage::default();
            usage.input_tokens = response
                .pointer("/usageMetadata/promptTokenCount")
                .and_then(Value::as_u64);
            usage.output_tokens = response
                .pointer("/usageMetadata/candidatesTokenCount")
                .and_then(Value::as_u64);
            usage.cached_input_tokens = response
                .pointer("/usageMetadata/cachedContentTokenCount")
                .and_then(Value::as_u64);
            VertexBatchItemOutcome::Ok { text, usage }
        }
        RouteKind::Anthropic => {
            let text = response
                .get("content")
                .and_then(Value::as_array)
                .map(|blocks| {
                    blocks
                        .iter()
                        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                        .filter_map(|b| b.get("text").and_then(Value::as_str))
                        .collect::<String>()
                })
                .unwrap_or_default();
            if text.trim().is_empty() {
                return VertexBatchItemOutcome::Failed(
                    "Claude batch item produced no text".to_owned(),
                );
            }
            let mut usage = Usage::default();
            usage.input_tokens = response
                .pointer("/usage/input_tokens")
                .and_then(Value::as_u64);
            usage.output_tokens = response
                .pointer("/usage/output_tokens")
                .and_then(Value::as_u64);
            usage.cached_input_tokens = response
                .pointer("/usage/cache_read_input_tokens")
                .and_then(Value::as_u64);
            VertexBatchItemOutcome::Ok { text, usage }
        }
        RouteKind::OpenAiMaas => {
            let body = response.get("body").unwrap_or(response);
            let text = body
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if text.trim().is_empty() {
                return VertexBatchItemOutcome::Failed(
                    "MaaS batch item produced no text".to_owned(),
                );
            }
            let mut usage = Usage::default();
            usage.input_tokens = body.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
            usage.output_tokens = body
                .pointer("/usage/completion_tokens")
                .and_then(Value::as_u64);
            VertexBatchItemOutcome::Ok { text, usage }
        }
    }
}

async fn upload_gcs_object(
    http: &Http,
    storage_host: &str,
    bucket: &str,
    object_name: &str,
    bytes: Vec<u8>,
) -> Result<()> {
    let mut url = url::Url::parse(&format!(
        "{}/upload/storage/v1/b/{}/o",
        storage_host.trim_end_matches('/'),
        encode_path_segment(bucket)
    ))?;
    url.query_pairs_mut()
        .append_pair("uploadType", "media")
        .append_pair("name", object_name);
    let client = reqwest()?;
    let (parts, ()) = http::Request::post(url.as_str())
        .header(CONTENT_TYPE, "application/jsonl")
        .body(())?
        .into_parts();
    let parts = http
        .authorized(parts)
        .await
        .map_err(|err| anyhow!("couldn't authorize Cloud Storage upload: {err}"))?;
    let response = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .body(bytes)
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
        .context("Cloud Storage JSONL upload failed")?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        bail!("Cloud Storage upload failed (HTTP {status}): {body}");
    }
    Ok(())
}

async fn list_gcs_objects(
    http: &Http,
    storage_host: &str,
    bucket: &str,
    prefix: &str,
) -> Result<Vec<String>> {
    let mut names = Vec::new();
    let mut page_token: Option<String> = None;
    for _ in 0..50 {
        let mut url = url::Url::parse(&format!(
            "{}/storage/v1/b/{}/o",
            storage_host.trim_end_matches('/'),
            encode_path_segment(bucket)
        ))?;
        {
            let mut query = url.query_pairs_mut();
            if !prefix.is_empty() {
                query.append_pair("prefix", prefix);
            }
            if let Some(token) = page_token.as_deref() {
                query.append_pair("pageToken", token);
            }
        }
        let payload = send_json(http, http::Method::GET, url.as_str(), None).await?;
        if let Some(items) = payload.get("items").and_then(Value::as_array) {
            for item in items {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    names.push(name.to_owned());
                }
            }
        }
        let next = payload
            .get("nextPageToken")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let Some(next) = next else { break };
        page_token = Some(next.to_owned());
    }
    names.sort();
    Ok(names)
}

async fn download_gcs_object(
    http: &Http,
    storage_host: &str,
    bucket: &str,
    object_name: &str,
) -> Result<String> {
    let mut url = url::Url::parse(&format!(
        "{}/storage/v1/b/{}/o/{}",
        storage_host.trim_end_matches('/'),
        encode_path_segment(bucket),
        encode_path_segment(object_name)
    ))?;
    url.query_pairs_mut().append_pair("alt", "media");
    let client = reqwest()?;
    let (parts, ()) = http::Request::get(url.as_str()).body(())?.into_parts();
    let parts = http
        .authorized(parts)
        .await
        .map_err(|err| anyhow!("couldn't authorize Cloud Storage download: {err}"))?;
    let response = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
        .context("Cloud Storage output download failed")?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("Cloud Storage download failed (HTTP {status}): {text}");
    }
    Ok(text)
}

async fn send_json(
    http: &Http,
    method: http::Method,
    uri: &str,
    body: Option<&Value>,
) -> Result<Value> {
    let client = reqwest()?;
    let mut builder = http::Request::builder().method(method).uri(uri);
    if body.is_some() {
        builder = builder.header(CONTENT_TYPE, "application/json");
    }
    let (parts, ()) = builder.body(())?.into_parts();
    let parts = http
        .authorized(parts)
        .await
        .map_err(|err| anyhow!("couldn't authorize Vertex AI batch request: {err}"))?;
    let mut req = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .timeout(REQUEST_TIMEOUT);
    if let Some(body) = body {
        req = req.body(serde_json::to_vec(body)?);
    }
    let response = req.send().await.context("Vertex AI batch request failed")?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("Vertex AI batch request failed (HTTP {status}): {text}");
    }
    if text.trim().is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(&text).context("Vertex AI batch response is not valid JSON")
}

async fn cancel_batch_job(http: &Http, cancel_url: &str) -> Result<()> {
    let client = reqwest()?;
    let (parts, ()) = http::Request::post(cancel_url)
        .header(CONTENT_TYPE, "application/json")
        .body(())?
        .into_parts();
    let parts = http
        .authorized(parts)
        .await
        .map_err(|err| anyhow!("couldn't authorize batch cancel request: {err}"))?;
    let response = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .body(b"{}".to_vec())
        .timeout(CANCEL_TIMEOUT)
        .send()
        .await?;
    let status = response.status();
    if !status.is_success() && status != StatusCode::NOT_FOUND {
        let body = response.text().await.unwrap_or_default();
        tracing::warn!("Vertex AI batch cancel returned {status}: {body}");
    }
    Ok(())
}

/// Percent-encodes a Cloud Storage bucket or object name as a single URL path
/// segment (so `/` becomes `%2F`, as required by the GCS JSON API).
fn encode_path_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpListener,
    };

    use super::*;

    async fn spawn_mock_server(
        handler: impl Fn(String, String, String) -> (u16, String) + Send + Sync + 'static,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let handler = Arc::clone(&handler);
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
                    let first = raw.lines().next().unwrap_or_default();
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or_default().to_owned();
                    let path = parts.next().unwrap_or_default().to_owned();
                    let body = raw
                        .split_once("\r\n\r\n")
                        .map(|(_, b)| b.to_owned())
                        .unwrap_or_default();
                    let (status, reply_body) = handler(method, path, body);
                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        _ => "Error",
                    };
                    let reply = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply_body}",
                        reply_body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes()).await;
                });
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn parses_gcs_bucket_variants_and_rejects_empty() {
        assert_eq!(
            parse_gcs_bucket("gs://manga-batch").unwrap(),
            ("manga-batch".to_owned(), String::new())
        );
        assert_eq!(
            parse_gcs_bucket("gs://manga-batch/prefix/sub/").unwrap(),
            ("manga-batch".to_owned(), "prefix/sub".to_owned())
        );
        assert_eq!(
            parse_gcs_bucket("manga-batch/dir").unwrap(),
            ("manga-batch".to_owned(), "dir".to_owned())
        );
        assert!(parse_gcs_bucket("   ").is_err());
        assert!(parse_gcs_bucket("gs://bad bucket").is_err());
    }

    #[test]
    fn claude_batch_enforces_single_region_per_vertex_docs() {
        assert!(validate_batch_location(RouteKind::Gemini, "global").is_ok());
        assert!(validate_batch_location(RouteKind::Anthropic, "global").is_err());
        assert!(validate_batch_location(RouteKind::Anthropic, "us").is_err());
        assert!(validate_batch_location(RouteKind::Anthropic, "us-east5").is_ok());
        assert!(validate_batch_location(RouteKind::OpenAiMaas, "global").is_err());
        assert!(validate_batch_location(RouteKind::OpenAiMaas, "us-central1").is_ok());
    }

    #[test]
    fn maas_batch_support_matches_official_vertex_docs() {
        assert!(supports_maas_batch("openai/gpt-oss-120b-maas"));
        assert!(supports_maas_batch(
            "meta/llama-4-maverick-17b-128e-instruct-maas"
        ));
        assert!(supports_maas_batch(
            "meta/llama-4-scout-17b-16e-instruct-maas"
        ));
        assert!(!supports_maas_batch("deepseek-ai/deepseek-v4.1-flash-maas"));
        assert!(!supports_maas_batch(
            "deepseek-ai/deepseek-v4.1-flash-1017-maas"
        ));
        assert!(!supports_maas_batch("google/gemma-4-26b-a4b-it-maas"));
        assert!(!supports_maas_batch("zai-org/glm-5.2-maas"));
        assert!(!supports_maas_batch("xai/grok-4.7"));
    }

    #[tokio::test]
    async fn gemini_vertex_batch_uploads_polls_and_correlates_shuffled_output() {
        let uploaded_jsonl = Arc::new(Mutex::new(String::new()));
        let uploaded_ref = Arc::clone(&uploaded_jsonl);
        let polls = Arc::new(AtomicUsize::new(0));
        let polls_ref = Arc::clone(&polls);

        let server = spawn_mock_server(move |method, path, body| {
            if method == "POST" && path.starts_with("/upload/storage/v1/b/test-bucket/o") {
                *uploaded_ref.lock().unwrap() = body;
                (200, r#"{"name":"uploaded"}"#.to_owned())
            } else if method == "POST"
                && path == "/v1/projects/demo-proj/locations/global/batchPredictionJobs"
            {
                let req: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(req["model"], "publishers/google/models/gemini-3.8-flash");
                assert_eq!(req["inputConfig"]["instancesFormat"], "jsonl");
                assert_eq!(req["outputConfig"]["predictionsFormat"], "jsonl");
                (
                    200,
                    json!({
                        "name": "projects/demo-proj/locations/global/batchPredictionJobs/42",
                        "state": "JOB_STATE_PENDING"
                    })
                    .to_string(),
                )
            } else if method == "GET"
                && path == "/v1/projects/demo-proj/locations/global/batchPredictionJobs/42"
            {
                let count = polls_ref.fetch_add(1, Ordering::SeqCst);
                let state = if count == 0 {
                    "JOB_STATE_RUNNING"
                } else {
                    "JOB_STATE_SUCCEEDED"
                };
                (
                    200,
                    json!({
                        "name": "projects/demo-proj/locations/global/batchPredictionJobs/42",
                        "state": state,
                        "completionStats": { "successfulCount": "2", "failedCount": "0" },
                        "outputInfo": {
                            "gcsOutputDirectory": "gs://test-bucket/out/pred-1"
                        }
                    })
                    .to_string(),
                )
            } else if method == "GET" && path.starts_with("/storage/v1/b/test-bucket/o?") {
                (
                    200,
                    json!({
                        "items": [{ "name": "out/pred-1/predictions-0001.jsonl" }]
                    })
                    .to_string(),
                )
            } else if method == "GET"
                && path.starts_with(
                    "/storage/v1/b/test-bucket/o/out%2Fpred-1%2Fpredictions-0001.jsonl",
                )
            {
                // Return page 2 BEFORE page 1 to verify out-of-order correlation!
                let line_page_2 = json!({
                    "status": "",
                    "request": {
                        "contents": [{ "role": "user", "parts": [{ "text": "{\"p2_1\": \"犬\"}" }] }]
                    },
                    "response": {
                        "candidates": [{
                            "content": { "parts": [
                                { "thought": true, "text": "thinking..." },
                                { "text": "{\"p2_1\": \"Dog\"}" }
                            ]}
                        }],
                        "usageMetadata": { "promptTokenCount": 50, "candidatesTokenCount": 12 }
                    }
                });
                let line_page_1 = json!({
                    "status": "",
                    "request": {
                        "contents": [{ "role": "user", "parts": [{ "text": "{\"p1_1\": \"猫\"}" }] }]
                    },
                    "response": {
                        "candidates": [{
                            "content": { "parts": [{ "text": "{\"p1_1\": \"Cat\"}" }] }
                        }],
                        "usageMetadata": { "promptTokenCount": 40, "candidatesTokenCount": 10 }
                    }
                });
                (200, format!("{line_page_2}\n{line_page_1}\n"))
            } else {
                (400, format!("unexpected {method} {path}"))
            }
        })
        .await;

        let items = vec![
            VertexBatchItem {
                id: "page-0".to_owned(),
                keys: vec!["p1_1".to_owned()],
                system: "Translate.".to_owned(),
                prompt: r#"{"p1_1": "猫"}"#.to_owned(),
                image_base64: None,
                response_schema: None,
            },
            VertexBatchItem {
                id: "page-1".to_owned(),
                keys: vec!["p2_1".to_owned()],
                system: "Translate.".to_owned(),
                prompt: r#"{"p2_1": "犬"}"#.to_owned(),
                image_base64: None,
                response_schema: None,
            },
        ];
        let options = VertexBatchOptions {
            model_reference: "vertexai/gemini-3.8-flash".to_owned(),
            reasoning: None,
            generation: GenerationSettings::default(),
            safety_filter: SafetyFilter::Default,
            max_output_tokens: Some(65_536),
        };
        let mut states = Vec::new();
        let result = run_vertex_batch_with_hosts(
            &Http::default(),
            &server,
            &server,
            "demo-proj",
            "global",
            "test-bucket",
            "",
            RouteKind::Gemini,
            "gemini-3.8-flash",
            &options,
            &items,
            Duration::from_millis(5),
            Duration::from_millis(10),
            |p| states.push(p.state),
            std::future::pending(),
        )
        .await
        .unwrap();

        assert_eq!(states, vec!["JOB_STATE_PENDING", "JOB_STATE_RUNNING"]);
        let VertexBatchRunResult::Completed { outcomes, .. } = result else {
            panic!("expected Completed");
        };
        assert_eq!(outcomes.len(), 2);
        match &outcomes[0] {
            VertexBatchItemOutcome::Ok { text, usage } => {
                assert_eq!(text, r#"{"p1_1": "Cat"}"#);
                assert_eq!(usage.input_tokens, Some(40));
            }
            other => panic!("unexpected page 0 outcome: {other:?}"),
        }
        match &outcomes[1] {
            VertexBatchItemOutcome::Ok { text, usage } => {
                assert_eq!(text, r#"{"p2_1": "Dog"}"#);
                assert_eq!(usage.input_tokens, Some(50));
            }
            other => panic!("unexpected page 1 outcome: {other:?}"),
        }
    }

    #[tokio::test]
    async fn cancellation_invokes_vertex_batch_cancel_endpoint() {
        let cancelled_remote = Arc::new(AtomicUsize::new(0));
        let cancelled_ref = Arc::clone(&cancelled_remote);
        let server = spawn_mock_server(move |method, path, _| {
            if method == "POST" && path.starts_with("/upload/storage/v1/") {
                (200, "{}".to_owned())
            } else if method == "POST" && path.ends_with("/batchPredictionJobs") {
                (
                    200,
                    json!({
                        "name": "projects/p/locations/global/batchPredictionJobs/99",
                        "state": "JOB_STATE_QUEUED"
                    })
                    .to_string(),
                )
            } else if method == "POST" && path.ends_with("/batchPredictionJobs/99:cancel") {
                cancelled_ref.fetch_add(1, Ordering::SeqCst);
                (200, "{}".to_owned())
            } else {
                (400, format!("unexpected {method} {path}"))
            }
        })
        .await;

        let items = vec![VertexBatchItem {
            id: "page-0".to_owned(),
            keys: vec!["p1_1".to_owned()],
            system: "Translate.".to_owned(),
            prompt: r#"{"p1_1": "猫"}"#.to_owned(),
            image_base64: None,
            response_schema: None,
        }];
        let options = VertexBatchOptions {
            model_reference: "vertexai/gemini-3.8-flash".to_owned(),
            reasoning: None,
            generation: GenerationSettings::default(),
            safety_filter: SafetyFilter::Default,
            max_output_tokens: Some(65_536),
        };
        let result = run_vertex_batch_with_hosts(
            &Http::default(),
            &server,
            &server,
            "p",
            "global",
            "b",
            "",
            RouteKind::Gemini,
            "gemini-3.8-flash",
            &options,
            &items,
            Duration::from_secs(10),
            Duration::from_secs(30),
            |_| {},
            async { tokio::time::sleep(Duration::from_millis(10)).await },
        )
        .await
        .unwrap();

        assert!(matches!(result, VertexBatchRunResult::Cancelled { .. }));
        assert_eq!(cancelled_remote.load(Ordering::SeqCst), 1);
    }
}

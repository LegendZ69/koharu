//! Unified multi-provider official asynchronous Batch API dispatcher.
//!
//! Strictly implements each supported provider's official Batch API specification:
//! - **Google Cloud Vertex AI** (`vertexai` & Vertex-OAuth `gcp.gemini`):
//!   `batchPredictionJobs` over Cloud Storage JSONL (`vertex_batch.rs`, 50% off,
//!   up to 200,000 requests / 1 GB).
//! - **Gemini Developer API** (`gcp.gemini` Generative Language):
//!   `POST /v1beta/models/{id}:batchGenerateContent` (inline `inlinedRequests`
//!   <= 16 MB or Files API JSONL up to 2 GB, 50% off), poll `GET /v1beta/{name}`,
//!   cancel `POST /v1beta/{name}:cancel`.
//! - **Anthropic** (`anthropic`):
//!   `POST /v1/messages/batches` (inline JSON array up to 100,000 requests /
//!   256 MB, 50% off), poll `GET /v1/messages/batches/{id}`, cancel
//!   `POST /v1/messages/batches/{id}/cancel`, stream JSONL from `results_url`.
//! - **OpenAI** (`openai`):
//!   `POST /v1/files` (`purpose=batch`, up to 50,000 requests / 200 MB) +
//!   `POST /v1/batches` (`endpoint=/v1/chat/completions`, `completion_window=24h`,
//!   50% off), poll `GET /v1/batches/{id}`, cancel `POST /v1/batches/{id}/cancel`,
//!   download `GET /v1/files/{output_file_id}/content`.
//! - **OpenRouter** (`openrouter`, models with `:batch` variant support):
//!   `POST /api/v1/batches` (inline JSON array up to 200 MB, 50% off), poll
//!   `GET /api/v1/batches/{id}`, cancel `POST /api/v1/batches/{id}/cancel`, read
//!   inline `results` or paginate `GET /api/v1/batches/{id}/results`.
//! - **Groq** (`groq`):
//!   OpenAI-compatible `POST /openai/v1/files` + `POST /openai/v1/batches`
//!   (up to 50,000 requests / 200 MB, 50% off).
//! - **Mistral AI** (`mistral`):
//!   `POST /v1/files` (`purpose=batch`, `{ custom_id, body }` lines) +
//!   `POST /v1/batch/jobs` (`{ model, endpoint, input_files }`, 50% off), poll
//!   `GET /v1/batch/jobs/{id}`, cancel `POST /v1/batch/jobs/{id}/cancel`,
//!   download `GET /v1/files/{output_file}/content`.
//! - **xAI** (`xai`):
//!   OpenAI-compatible `POST /v1/files` (max 50 MB) + `POST /v1/batches`
//!   (50% off).

use std::{
    collections::HashMap,
    future::Future,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, bail};
use http::{HeaderName, HeaderValue, Method, StatusCode, header::CONTENT_TYPE};
use rig_core::{
    completion::{Effort, Reasoning, Usage},
    providers::{anthropic, gemini as rig_gemini, groq, mistral, openai, openrouter, xai},
};
use serde_json::{Map, Value, json};

use super::{
    Http, base_url, endpoint,
    gemini::{self, ResolvedGeminiTarget},
    google_auth::{GoogleCredential, load_credential},
    key, openrouter_live, reqwest,
    vertex::{self, RouteKind, route_kind},
    vertex_batch::{
        self, VertexBatchItem, VertexBatchItemOutcome, VertexBatchOptions, VertexBatchProgress,
        VertexBatchRunResult,
    },
};
use crate::{KOHARU, ModelBatchApi};

const ANTHROPIC_DEFAULT_BASE: &str = "https://api.anthropic.com";
const ANTHROPIC_API_VERSION: &str = "2023-06-01";
const OPENAI_DEFAULT_BASE: &str = "https://api.openai.com/v1";
const OPENROUTER_DEFAULT_BASE: &str = "https://openrouter.ai/api/v1";
const GROQ_DEFAULT_BASE: &str = "https://api.groq.com/openai/v1";
const MISTRAL_DEFAULT_BASE: &str = "https://api.mistral.ai/v1";
const XAI_DEFAULT_BASE: &str = "https://api.x.ai/v1";

const GEMINI_INLINE_BATCH_BYTES: usize = 16 * 1024 * 1024;
const GEMINI_FILE_BATCH_BYTES: usize = 2_000_000_000;
const ANTHROPIC_MAX_REQUESTS: usize = 100_000;
const ANTHROPIC_MAX_BYTES: usize = 256 * 1024 * 1024;
const OPENAI_MAX_REQUESTS: usize = 50_000;
const OPENAI_MAX_BYTES: usize = 200 * 1024 * 1024;
const OPENROUTER_MAX_BYTES: usize = 200 * 1024 * 1024;
const XAI_MAX_BYTES: usize = 50 * 1024 * 1024;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const CANCEL_TIMEOUT: Duration = Duration::from_secs(10);
const INITIAL_POLL: Duration = Duration::from_secs(5);
const MAX_POLL: Duration = Duration::from_secs(30);

/// Returned by [`run_provider_batch`] when a provider rejects batch submission
/// *before* creating a batch job because the model, account provider
/// restrictions, or inputs (such as inline base64 images on OpenRouter) are
/// ineligible for asynchronous batching. Callers with `use_batch_api` enabled
/// should fall back to real-time translation (`batching`).
#[derive(Clone, Debug)]
pub struct BatchApiUnavailable {
    pub reason: String,
}

impl std::fmt::Display for BatchApiUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for BatchApiUnavailable {}

pub(super) fn openrouter_batch_capability(support: openrouter_live::BatchSupport) -> ModelBatchApi {
    match support {
        openrouter_live::BatchSupport::Supported => ModelBatchApi {
            supported: true,
            api_name: Some("OpenRouter Batch API".to_owned()),
            discount: Some("50% off".to_owned()),
            requires_gcs_bucket: false,
            max_requests: None,
            max_input_mb: Some(200),
            unavailable_reason: None,
        },
        openrouter_live::BatchSupport::Unsupported(reason) => ModelBatchApi {
            supported: false,
            unavailable_reason: Some(reason),
            ..ModelBatchApi::default()
        },
    }
}

/// Static capability assessment for a `(vendor, model_id)` pair without async I/O.
/// Async callers should prefer [`batch_api_capability`] so live credentials
/// (Vertex Express vs OAuth/SA, Gemini route, OpenRouter `:batch` variants)
/// are detected accurately.
#[must_use]
pub fn batch_api_capability_static(
    vendor: &str,
    model_id: &str,
    vertex_express: Option<bool>,
    openrouter_supports_batch: Option<bool>,
) -> ModelBatchApi {
    batch_api_capability_with_location(
        vendor,
        model_id,
        vertex_express,
        None,
        openrouter_supports_batch,
    )
}

/// Like [`batch_api_capability_static`], additionally validating the configured
/// Vertex AI `location` against official single-region requirements for Claude
/// and open-model MaaS Batch Prediction.
#[must_use]
pub fn batch_api_capability_with_location(
    vendor: &str,
    model_id: &str,
    vertex_express: Option<bool>,
    vertex_location: Option<&str>,
    openrouter_supports_batch: Option<bool>,
) -> ModelBatchApi {
    match vendor {
        vertex::PROVIDER_NAME => {
            if vertex_express == Some(true) {
                return ModelBatchApi {
                    supported: false,
                    unavailable_reason: Some(
                        "Vertex AI Express Mode API keys do not support Batch Prediction (requires Service Account or Google sign-in)."
                            .to_owned(),
                    ),
                    ..ModelBatchApi::default()
                };
            }
            match route_kind(model_id) {
                Some(RouteKind::Gemini) => ModelBatchApi {
                    supported: true,
                    api_name: Some("Vertex AI Batch Prediction".to_owned()),
                    discount: Some("50% off".to_owned()),
                    requires_gcs_bucket: true,
                    max_requests: Some(vertex_batch::MAX_BATCH_REQUESTS as u32),
                    max_input_mb: Some(1_000),
                    unavailable_reason: None,
                },
                Some(RouteKind::Anthropic) => {
                    if let Some(loc) = vertex_location
                        && vertex_batch::is_global_or_multi_region(loc)
                    {
                        let effective = if loc.trim().is_empty() {
                            vertex::DEFAULT_LOCATION
                        } else {
                            loc.trim()
                        };
                        return ModelBatchApi {
                            supported: false,
                            unavailable_reason: Some(format!(
                                "Vertex AI Claude Batch Prediction requires a single-region location (such as us-east5, us-central1, europe-west1, or asia-southeast1) in Settings → Providers → Google Vertex AI; `{effective}` only supports real-time requests."
                            )),
                            ..ModelBatchApi::default()
                        };
                    }
                    ModelBatchApi {
                        supported: true,
                        api_name: Some("Vertex AI Batch Prediction (Claude)".to_owned()),
                        discount: Some("50% off".to_owned()),
                        requires_gcs_bucket: true,
                        max_requests: Some(vertex_batch::MAX_BATCH_REQUESTS as u32),
                        max_input_mb: Some(1_000),
                        unavailable_reason: None,
                    }
                }
                Some(RouteKind::OpenAiMaas) => {
                    if !vertex_batch::supports_maas_batch(model_id) {
                        return ModelBatchApi {
                            supported: false,
                            unavailable_reason: Some(
                                "This Vertex AI open/partner model does not support asynchronous Batch Prediction per official Vertex AI docs (uses real-time Pay-Go)."
                                    .to_owned(),
                            ),
                            ..ModelBatchApi::default()
                        };
                    }
                    if let Some(loc) = vertex_location
                        && vertex_batch::is_global_or_multi_region(loc)
                    {
                        let effective = if loc.trim().is_empty() {
                            vertex::DEFAULT_LOCATION
                        } else {
                            loc.trim()
                        };
                        return ModelBatchApi {
                            supported: false,
                            unavailable_reason: Some(format!(
                                "Vertex AI open-model Batch Prediction requires a single-region location (such as us-central1 for gpt-oss 120B or us-east5 for Llama 4) in Settings → Providers → Google Vertex AI; `{effective}` only supports real-time requests."
                            )),
                            ..ModelBatchApi::default()
                        };
                    }
                    ModelBatchApi {
                        supported: true,
                        api_name: Some("Vertex AI Batch Prediction (MaaS)".to_owned()),
                        discount: Some("50% off".to_owned()),
                        requires_gcs_bucket: true,
                        max_requests: Some(vertex_batch::MAX_BATCH_REQUESTS as u32),
                        max_input_mb: Some(1_000),
                        unavailable_reason: None,
                    }
                }
                None => ModelBatchApi {
                    supported: false,
                    unavailable_reason: Some(
                        "This Vertex AI model does not expose a supported Batch Prediction route."
                            .to_owned(),
                    ),
                    ..ModelBatchApi::default()
                },
            }
        }
        rig_gemini::PROVIDER_NAME => {
            if vertex_express == Some(true) {
                return ModelBatchApi {
                    supported: false,
                    unavailable_reason: Some(
                        "This API key was rejected by Gemini Developer API and routed to Vertex AI Express Mode, which does not support Batch Prediction. Use a Google AI Studio key enabled for the Generative Language API for Gemini Batch API."
                            .to_owned(),
                    ),
                    ..ModelBatchApi::default()
                };
            }
            ModelBatchApi {
                supported: true,
                api_name: Some("Gemini Batch API".to_owned()),
                discount: Some("50% off".to_owned()),
                requires_gcs_bucket: false,
                max_requests: None,
                max_input_mb: Some(2_048),
                unavailable_reason: None,
            }
        }
        anthropic::PROVIDER_NAME => ModelBatchApi {
            supported: true,
            api_name: Some("Anthropic Message Batches API".to_owned()),
            discount: Some("50% off".to_owned()),
            requires_gcs_bucket: false,
            max_requests: Some(ANTHROPIC_MAX_REQUESTS as u32),
            max_input_mb: Some(256),
            unavailable_reason: None,
        },
        openai::PROVIDER_NAME => ModelBatchApi {
            supported: true,
            api_name: Some("OpenAI Batch API".to_owned()),
            discount: Some("50% off".to_owned()),
            requires_gcs_bucket: false,
            max_requests: Some(OPENAI_MAX_REQUESTS as u32),
            max_input_mb: Some(200),
            unavailable_reason: None,
        },
        openrouter::PROVIDER_NAME => {
            if let Some(supported) = openrouter_supports_batch {
                let support = if supported {
                    openrouter_live::BatchSupport::Supported
                } else {
                    openrouter_live::BatchSupport::Unsupported(
                        openrouter_live::REASON_NO_BATCH_ENDPOINT.to_owned(),
                    )
                };
                return openrouter_batch_capability(support);
            }
            if let Some(cached) = openrouter_live::cached_batch_support_detail(model_id) {
                return openrouter_batch_capability(cached);
            }
            let support = if openrouter_default_batch_supported(model_id) {
                openrouter_live::BatchSupport::Supported
            } else {
                openrouter_live::BatchSupport::Unsupported(
                    openrouter_live::REASON_NO_BATCH_ENDPOINT.to_owned(),
                )
            };
            openrouter_batch_capability(support)
        }
        groq::PROVIDER_NAME => ModelBatchApi {
            supported: true,
            api_name: Some("Groq Batch API".to_owned()),
            discount: Some("50% off".to_owned()),
            requires_gcs_bucket: false,
            max_requests: Some(OPENAI_MAX_REQUESTS as u32),
            max_input_mb: Some(200),
            unavailable_reason: None,
        },
        mistral::PROVIDER_NAME => ModelBatchApi {
            supported: true,
            api_name: Some("Mistral Batch API".to_owned()),
            discount: Some("50% off".to_owned()),
            requires_gcs_bucket: false,
            max_requests: Some(1_000_000),
            max_input_mb: Some(512),
            unavailable_reason: None,
        },
        xai::PROVIDER_NAME => ModelBatchApi {
            supported: true,
            api_name: Some("xAI Batch API".to_owned()),
            discount: Some("50% off".to_owned()),
            requires_gcs_bucket: false,
            max_requests: Some(OPENAI_MAX_REQUESTS as u32),
            max_input_mb: Some(50),
            unavailable_reason: None,
        },
        KOHARU | "ollama" | "lmstudio" => ModelBatchApi {
            supported: false,
            unavailable_reason: Some(
                "Local models run directly on this machine without a cloud Batch API.".to_owned(),
            ),
            ..ModelBatchApi::default()
        },
        "deepseek" => ModelBatchApi {
            supported: false,
            unavailable_reason: Some(
                "DeepSeek API does not offer a separate async Batch API (uses real-time concurrency and off-peak pricing)."
                    .to_owned(),
            ),
            ..ModelBatchApi::default()
        },
        _ => ModelBatchApi {
            supported: false,
            unavailable_reason: Some(
                "This provider does not expose an official asynchronous Batch API.".to_owned(),
            ),
            ..ModelBatchApi::default()
        },
    }
}

/// Conservative fallback before live OpenRouter `/models/user` and
/// `/models?endpoints=/api/v1/batches` load: checks explicit `:batch` suffix
/// or major batch-enabled OpenRouter upstreams.
fn openrouter_default_batch_supported(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    if lower.ends_with(":batch") {
        return true;
    }
    matches!(
        lower.split_once('/').map(|(p, _)| p),
        Some("openai" | "anthropic" | "google" | "x-ai" | "mistralai")
    )
}

/// Synchronous capability resolver for a `vendor/model` reference that reads
/// locally configured provider settings (such as Vertex AI location) without
/// async network or keychain I/O.
#[must_use]
pub fn batch_api_capability_sync(reference: &str) -> ModelBatchApi {
    let Some((vendor, model_id)) = reference.split_once('/') else {
        return ModelBatchApi::default();
    };
    match vendor {
        vertex::PROVIDER_NAME => {
            let location = super::provider_location(vertex::PROVIDER_NAME);
            batch_api_capability_with_location(
                vendor,
                model_id,
                None,
                Some(location.as_deref().unwrap_or(vertex::DEFAULT_LOCATION)),
                None,
            )
        }
        openrouter::PROVIDER_NAME => {
            batch_api_capability_with_location(vendor, model_id, None, None, None)
        }
        _ => batch_api_capability_static(vendor, model_id, None, None),
    }
}

/// Live asynchronous capability resolver for a `vendor/model` reference.
/// Inspects active Vertex credentials (Express API key vs OAuth/SA) and
/// configured Vertex AI location, live `gcp.gemini` routing (Generative
/// Language vs Vertex Express vs Vertex OAuth), and live/cached OpenRouter
/// `:batch` availability.
pub async fn batch_api_capability(reference: &str) -> ModelBatchApi {
    let Some((vendor, model_id)) = reference.split_once('/') else {
        return ModelBatchApi::default();
    };
    match vendor {
        vertex::PROVIDER_NAME => {
            let is_express = load_credential(vertex::PROVIDER_NAME)
                .await
                .ok()
                .flatten()
                .map(|cred| matches!(cred, GoogleCredential::ApiKey(_)));
            let location = super::provider_location(vertex::PROVIDER_NAME);
            batch_api_capability_with_location(
                vendor,
                model_id,
                is_express,
                Some(location.as_deref().unwrap_or(vertex::DEFAULT_LOCATION)),
                None,
            )
        }
        rig_gemini::PROVIDER_NAME => {
            let ep = endpoint(rig_gemini::PROVIDER_NAME).ok().flatten();
            match gemini::resolve_target_for_model(ep.as_ref(), Some(model_id))
                .await
                .ok()
                .flatten()
            {
                Some(ResolvedGeminiTarget::VertexExpress { .. }) => {
                    batch_api_capability_static(vendor, model_id, Some(true), None)
                }
                Some(ResolvedGeminiTarget::VertexOAuth { .. }) => ModelBatchApi {
                    supported: true,
                    api_name: Some("Vertex AI Batch Prediction".to_owned()),
                    discount: Some("50% off".to_owned()),
                    requires_gcs_bucket: true,
                    max_requests: Some(vertex_batch::MAX_BATCH_REQUESTS as u32),
                    max_input_mb: Some(1_000),
                    unavailable_reason: None,
                },
                _ => batch_api_capability_static(vendor, model_id, Some(false), None),
            }
        }
        openrouter::PROVIDER_NAME => {
            if let Some(live) = openrouter_live::batch_support(model_id).await {
                openrouter_batch_capability(live)
            } else {
                batch_api_capability_static(vendor, model_id, None, None)
            }
        }
        _ => batch_api_capability_static(vendor, model_id, None, None),
    }
}

/// Runs `items` through the dynamically detected provider's official
/// asynchronous Batch API, polling until completion (and invoking the
/// provider's official cancel endpoint if `cancel` resolves).
pub async fn run_provider_batch<F, C>(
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
    let (vendor, model_id) = options
        .model_reference
        .split_once('/')
        .with_context(|| format!("invalid model reference `{}`", options.model_reference))?;

    match vendor {
        vertex::PROVIDER_NAME => {
            vertex_batch::run_vertex_batch(options, items, on_progress, cancel).await
        }
        rig_gemini::PROVIDER_NAME => {
            run_gemini_batch(model_id, options, items, on_progress, cancel).await
        }
        anthropic::PROVIDER_NAME => {
            let api_key = key(vendor)
                .await?
                .context("Anthropic has no API key configured")?;
            let base = base_url(vendor)?.unwrap_or_else(|| ANTHROPIC_DEFAULT_BASE.to_owned());
            run_anthropic_batch_with_base(
                &base,
                &api_key,
                model_id,
                options,
                items,
                INITIAL_POLL,
                MAX_POLL,
                on_progress,
                cancel,
            )
            .await
        }
        openai::PROVIDER_NAME => {
            let api_key = key(vendor)
                .await?
                .context("OpenAI has no API key configured")?;
            let base = base_url(vendor)?.unwrap_or_else(|| OPENAI_DEFAULT_BASE.to_owned());
            run_openai_compat_batch_with_base(
                "OpenAI",
                &base,
                &api_key,
                model_id,
                OPENAI_MAX_REQUESTS,
                OPENAI_MAX_BYTES,
                true,
                options,
                items,
                INITIAL_POLL,
                MAX_POLL,
                on_progress,
                cancel,
            )
            .await
        }
        groq::PROVIDER_NAME => {
            let api_key = key(vendor)
                .await?
                .context("Groq has no API key configured")?;
            let base = base_url(vendor)?.unwrap_or_else(|| GROQ_DEFAULT_BASE.to_owned());
            run_openai_compat_batch_with_base(
                "Groq",
                &base,
                &api_key,
                model_id,
                OPENAI_MAX_REQUESTS,
                OPENAI_MAX_BYTES,
                false,
                options,
                items,
                INITIAL_POLL,
                MAX_POLL,
                on_progress,
                cancel,
            )
            .await
        }
        xai::PROVIDER_NAME => {
            let api_key = key(vendor)
                .await?
                .context("xAI has no API key configured")?;
            let base = base_url(vendor)?.unwrap_or_else(|| XAI_DEFAULT_BASE.to_owned());
            run_openai_compat_batch_with_base(
                "xAI",
                &base,
                &api_key,
                model_id,
                OPENAI_MAX_REQUESTS,
                XAI_MAX_BYTES,
                false,
                options,
                items,
                INITIAL_POLL,
                MAX_POLL,
                on_progress,
                cancel,
            )
            .await
        }
        mistral::PROVIDER_NAME => {
            let api_key = key(vendor)
                .await?
                .context("Mistral has no API key configured")?;
            let base = base_url(vendor)?.unwrap_or_else(|| MISTRAL_DEFAULT_BASE.to_owned());
            run_mistral_batch_with_base(
                &base,
                &api_key,
                model_id,
                options,
                items,
                INITIAL_POLL,
                MAX_POLL,
                on_progress,
                cancel,
            )
            .await
        }
        openrouter::PROVIDER_NAME => {
            let api_key = key(vendor)
                .await?
                .context("OpenRouter has no API key configured")?;
            let base = base_url(vendor)?.unwrap_or_else(|| OPENROUTER_DEFAULT_BASE.to_owned());
            run_openrouter_batch_with_base(
                &base,
                &api_key,
                model_id,
                options,
                items,
                INITIAL_POLL,
                MAX_POLL,
                on_progress,
                cancel,
            )
            .await
        }
        _ => bail!("Provider `{vendor}` does not support an official asynchronous Batch API"),
    }
}

// ---------------------------------------------------------------------------
// 1. Gemini Developer API Batch (`POST /v1beta/models/{id}:batchGenerateContent`)
// ---------------------------------------------------------------------------

async fn run_gemini_batch<F, C>(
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
    let ep = endpoint(rig_gemini::PROVIDER_NAME)?;
    let target = gemini::resolve_target_for_model(ep.as_ref(), Some(model_id))
        .await?
        .context("Google Gemini has no API key or sign-in configured")?;
    match target {
        ResolvedGeminiTarget::VertexExpress { .. } => {
            bail!(
                "Vertex AI Express Mode API keys do not support Batch Prediction (switch to real-time Auto batching or sign in with Google/Service Account)"
            )
        }
        ResolvedGeminiTarget::VertexOAuth {
            host,
            project,
            http,
        } => {
            let vertex_ep = endpoint(vertex::PROVIDER_NAME)?;
            let bucket_raw = ep
                .as_ref()
                .and_then(|e| e.batch_bucket.as_deref())
                .or_else(|| vertex_ep.as_ref().and_then(|e| e.batch_bucket.as_deref()))
                .unwrap_or_default();
            vertex_batch::run_vertex_batch_with_http(
                &http,
                &host,
                &project,
                vertex::DEFAULT_LOCATION,
                bucket_raw,
                RouteKind::Gemini,
                model_id,
                options,
                items,
                on_progress,
                cancel,
            )
            .await
        }
        ResolvedGeminiTarget::GenerativeLanguage {
            base_url,
            api_key,
            http,
        } => {
            run_gemini_developer_batch_with_base(
                &http,
                &base_url,
                api_key.as_deref(),
                model_id,
                options,
                items,
                INITIAL_POLL,
                MAX_POLL,
                on_progress,
                cancel,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_gemini_developer_batch_with_base<F, C>(
    http: &Http,
    base_url: &str,
    api_key: Option<&str>,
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
    let root = base_url.trim_end_matches('/');
    let stamp = now_millis();

    let mut inlined_requests = Vec::with_capacity(items.len());
    let mut jsonl_bytes = Vec::new();
    for item in items {
        let req = vertex_batch::build_gemini_request_body(model_id, options, item);
        let line = json!({ "key": item.id, "request": req });
        serde_json::to_writer(&mut jsonl_bytes, &line)?;
        jsonl_bytes.push(b'\n');
        inlined_requests.push(json!({
            "request": req,
            "metadata": { "key": item.id },
        }));
    }
    if jsonl_bytes.len() > GEMINI_FILE_BATCH_BYTES {
        bail!(
            "Gemini Batch API input exceeds the 2 GB file limit ({} bytes)",
            jsonl_bytes.len()
        );
    }

    let input_config = if jsonl_bytes.len() <= GEMINI_INLINE_BATCH_BYTES {
        json!({
            "requests": {
                "requests": inlined_requests,
            }
        })
    } else {
        let uploaded_name = upload_gemini_batch_file(
            http,
            root,
            api_key,
            &format!("koharu-batch-{stamp}.jsonl"),
            jsonl_bytes,
        )
        .await?;
        json!({ "fileName": uploaded_name })
    };

    let create_url = format!("{root}/v1beta/models/{model_id}:batchGenerateContent");
    let create_body = json!({
        "batch": {
            "displayName": format!("koharu-translate-{stamp}"),
            "inputConfig": input_config,
        }
    });
    let created =
        send_gemini_json(http, Method::POST, &create_url, api_key, Some(&create_body)).await?;
    let op_name = created
        .get("name")
        .and_then(Value::as_str)
        .context("Gemini Batch API response missing operation `name`")?
        .to_owned();
    let op_path = op_name.trim_start_matches('/');
    let get_url = format!("{root}/v1beta/{op_path}");
    let cancel_url = format!("{root}/v1beta/{op_path}:cancel");

    let mut cancel = std::pin::pin!(cancel);
    let mut poll_delay = initial_poll;
    let mut op = created;

    loop {
        let done = op.get("done").and_then(Value::as_bool).unwrap_or(false);
        let state = op
            .pointer("/metadata/state")
            .or_else(|| op.get("state"))
            .and_then(Value::as_str)
            .unwrap_or(if done {
                "BATCH_STATE_SUCCEEDED"
            } else {
                "BATCH_STATE_PENDING"
            })
            .to_owned();
        let completed = op
            .pointer("/metadata/batchStats/successfulRequestCount")
            .and_then(parse_json_u64)
            .unwrap_or(0);
        let failed = op
            .pointer("/metadata/batchStats/failedRequestCount")
            .and_then(parse_json_u64)
            .unwrap_or(0);
        let total = op
            .pointer("/metadata/batchStats/requestCount")
            .and_then(parse_json_u64)
            .unwrap_or(items.len() as u64);

        if done
            || matches!(
                state.as_str(),
                "BATCH_STATE_SUCCEEDED"
                    | "BATCH_STATE_FAILED"
                    | "BATCH_STATE_CANCELLED"
                    | "BATCH_STATE_EXPIRED"
            )
        {
            if state == "BATCH_STATE_CANCELLED" {
                return Ok(VertexBatchRunResult::Cancelled { job_name: op_name });
            }
            if let Some(err) = op.get("error") {
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Gemini Batch API error");
                bail!("Gemini Batch API job `{op_name}` failed: {msg}");
            }
            if matches!(state.as_str(), "BATCH_STATE_FAILED" | "BATCH_STATE_EXPIRED") {
                bail!("Gemini Batch API job `{op_name}` ended with {state}");
            }
            break;
        }

        on_progress(VertexBatchProgress {
            job_name: op_name.clone(),
            state,
            completed,
            failed,
            total,
            poll_wait: poll_delay,
        });

        tokio::select! {
            () = &mut cancel => {
                let _ = cancel_gemini_batch(http, &cancel_url, api_key).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: op_name });
            }
            () = tokio::time::sleep(poll_delay) => {}
        }
        poll_delay = (poll_delay * 2).min(max_poll);
        op = tokio::select! {
            () = &mut cancel => {
                let _ = cancel_gemini_batch(http, &cancel_url, api_key).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: op_name });
            }
            res = send_gemini_json(http, Method::GET, &get_url, api_key, None) => res?,
        };
    }

    let response_obj = op.get("response").unwrap_or(&op);
    if let Some(inlined) = response_obj
        .pointer("/inlinedResponses/inlinedResponses")
        .or_else(|| response_obj.get("inlinedResponses"))
        .and_then(Value::as_array)
    {
        let outcomes = parse_gemini_inlined_responses(items, inlined);
        return Ok(VertexBatchRunResult::Completed {
            job_name: op_name,
            outcomes,
        });
    }

    let responses_file = response_obj
        .get("responsesFile")
        .or_else(|| op.pointer("/metadata/output/responsesFile"))
        .and_then(Value::as_str)
        .context("Gemini Batch API job finished without `inlinedResponses` or `responsesFile`")?;
    let download_url = format!(
        "{root}/download/v1beta/{}:download?alt=media",
        responses_file.trim_start_matches('/')
    );
    let content = send_gemini_text(http, Method::GET, &download_url, api_key).await?;
    let outcomes = parse_gemini_file_responses(items, &content);
    Ok(VertexBatchRunResult::Completed {
        job_name: op_name,
        outcomes,
    })
}

async fn upload_gemini_batch_file(
    http: &Http,
    root: &str,
    api_key: Option<&str>,
    display_name: &str,
    bytes: Vec<u8>,
) -> Result<String> {
    let start_url = format!("{root}/upload/v1beta/files");
    let meta = json!({ "file": { "displayName": display_name } });
    let meta_bytes = serde_json::to_vec(&meta)?;
    let mut builder = http::Request::post(&start_url)
        .header(CONTENT_TYPE, "application/json")
        .header("x-goog-upload-protocol", "resumable")
        .header("x-goog-upload-command", "start")
        .header(
            "x-goog-upload-header-content-length",
            bytes.len().to_string(),
        )
        .header("x-goog-upload-header-content-type", "application/jsonl");
    if let Some(key) = api_key {
        builder = builder.header("x-goog-api-key", key);
    }
    let (parts, ()) = builder.body(())?.into_parts();
    let parts = http.authorized(parts).await?;
    let client = reqwest()?;
    let start_resp = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .body(meta_bytes)
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
        .context("failed to initiate Gemini Files API upload")?;
    let status = start_resp.status();
    let upload_url = start_resp
        .headers()
        .get("x-goog-upload-url")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    if !status.is_success() {
        let body = start_resp.text().await.unwrap_or_default();
        bail!("Gemini Files API upload init answered {status}: {body}");
    }
    let upload_url =
        upload_url.context("Gemini Files API init response missing `x-goog-upload-url`")?;

    let mut upload_builder = http::Request::post(&upload_url)
        .header(CONTENT_TYPE, "application/jsonl")
        .header("x-goog-upload-offset", "0")
        .header("x-goog-upload-command", "upload, finalize");
    if let Some(key) = api_key {
        upload_builder = upload_builder.header("x-goog-api-key", key);
    }
    let (up_parts, ()) = upload_builder.body(())?.into_parts();
    let up_parts = http.authorized(up_parts).await?;
    let up_resp = client
        .request(up_parts.method, up_parts.uri.to_string())
        .headers(up_parts.headers)
        .body(bytes)
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
        .context("failed to upload JSONL to Gemini Files API")?;
    let up_status = up_resp.status();
    let up_text = up_resp.text().await.unwrap_or_default();
    if !up_status.is_success() {
        bail!("Gemini Files API upload answered {up_status}: {up_text}");
    }
    let up_json: Value = serde_json::from_str(&up_text)
        .context("Gemini Files API upload response was not valid JSON")?;
    up_json
        .pointer("/file/name")
        .or_else(|| up_json.get("name"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .context("Gemini Files API upload response missing `file.name`")
}

fn parse_gemini_inlined_responses(
    items: &[VertexBatchItem],
    rows: &[Value],
) -> Vec<VertexBatchItemOutcome> {
    let by_id: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (item.id.as_str(), idx))
        .collect();
    let mut outcomes: Vec<Option<VertexBatchItemOutcome>> = vec![None; items.len()];
    for (pos, row) in rows.iter().enumerate() {
        let target_idx = row
            .pointer("/metadata/key")
            .or_else(|| row.get("key"))
            .and_then(Value::as_str)
            .and_then(|id| by_id.get(id).copied())
            .or_else(|| (pos < items.len() && outcomes[pos].is_none()).then_some(pos));
        let Some(idx) = target_idx else {
            continue;
        };
        outcomes[idx] = Some(extract_gemini_batch_row(row));
    }
    finalize_outcomes(items, outcomes, "Gemini Batch API")
}

fn parse_gemini_file_responses(
    items: &[VertexBatchItem],
    content: &str,
) -> Vec<VertexBatchItemOutcome> {
    let by_id: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (item.id.as_str(), idx))
        .collect();
    let mut outcomes: Vec<Option<VertexBatchItemOutcome>> = vec![None; items.len()];
    let mut fallback_pos = 0usize;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(row) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let target_idx = row
            .get("key")
            .or_else(|| row.pointer("/metadata/key"))
            .and_then(Value::as_str)
            .and_then(|id| by_id.get(id).copied())
            .or_else(|| {
                while fallback_pos < items.len() && outcomes[fallback_pos].is_some() {
                    fallback_pos += 1;
                }
                (fallback_pos < items.len()).then_some(fallback_pos)
            });
        let Some(idx) = target_idx else {
            continue;
        };
        outcomes[idx] = Some(extract_gemini_batch_row(&row));
    }
    finalize_outcomes(items, outcomes, "Gemini Batch API")
}

fn extract_gemini_batch_row(row: &Value) -> VertexBatchItemOutcome {
    if let Some(err) = row.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| err.to_string());
        return VertexBatchItemOutcome::Failed(msg);
    }
    let Some(response) = row.get("response") else {
        return VertexBatchItemOutcome::Failed("Gemini batch row missing `response`".to_owned());
    };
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
        let finish = response
            .pointer("/candidates/0/finishReason")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        return VertexBatchItemOutcome::Failed(format!(
            "Gemini returned empty text (finishReason: {finish})"
        ));
    }
    let mut usage = Usage::default();
    usage.input_tokens = response
        .pointer("/usageMetadata/promptTokenCount")
        .and_then(Value::as_u64);
    usage.output_tokens = response
        .pointer("/usageMetadata/candidatesTokenCount")
        .and_then(Value::as_u64);
    usage.total_tokens = response
        .pointer("/usageMetadata/totalTokenCount")
        .and_then(Value::as_u64);
    usage.cached_input_tokens = response
        .pointer("/usageMetadata/cachedContentTokenCount")
        .and_then(Value::as_u64);
    VertexBatchItemOutcome::Ok { text, usage }
}

// ---------------------------------------------------------------------------
// 2. Anthropic Message Batches API (`POST /v1/messages/batches`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn run_anthropic_batch_with_base<F, C>(
    base_url: &str,
    api_key: &str,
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
    if items.len() > ANTHROPIC_MAX_REQUESTS {
        bail!(
            "Anthropic Message Batches API supports at most {ANTHROPIC_MAX_REQUESTS} requests per batch (got {})",
            items.len()
        );
    }
    let root = normalize_v1_root(base_url);
    let requests: Vec<Value> = items
        .iter()
        .map(|item| build_anthropic_batch_request(model_id, options, item))
        .collect();
    let payload = json!({ "requests": requests });
    let payload_bytes = serde_json::to_vec(&payload)?;
    if payload_bytes.len() > ANTHROPIC_MAX_BYTES {
        bail!(
            "Anthropic Message Batches payload exceeds the 256 MB limit ({} bytes)",
            payload_bytes.len()
        );
    }

    let headers = [
        ("x-api-key", api_key),
        ("anthropic-version", ANTHROPIC_API_VERSION),
    ];
    let create_url = format!("{root}/messages/batches");
    let created = send_raw_json(Method::POST, &create_url, &headers, Some(payload_bytes)).await?;
    let batch_id = created
        .get("id")
        .and_then(Value::as_str)
        .context("Anthropic Message Batches response missing `id`")?
        .to_owned();
    let get_url = format!("{root}/messages/batches/{batch_id}");
    let cancel_url = format!("{root}/messages/batches/{batch_id}/cancel");

    let mut cancel = std::pin::pin!(cancel);
    let mut poll_delay = initial_poll;
    let mut batch = created;

    loop {
        let status = batch
            .get("processing_status")
            .and_then(Value::as_str)
            .unwrap_or("in_progress")
            .to_owned();
        let succeeded = batch
            .pointer("/request_counts/succeeded")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let errored = batch
            .pointer("/request_counts/errored")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let expired = batch
            .pointer("/request_counts/expired")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let canceled = batch
            .pointer("/request_counts/canceled")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let failed = errored + expired + canceled;

        if status == "ended" {
            break;
        }

        on_progress(VertexBatchProgress {
            job_name: batch_id.clone(),
            state: format!("Anthropic Batch: {status}"),
            completed: succeeded,
            failed,
            total: items.len() as u64,
            poll_wait: poll_delay,
        });

        tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id });
            }
            () = tokio::time::sleep(poll_delay) => {}
        }
        poll_delay = (poll_delay * 2).min(max_poll);
        batch = tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id });
            }
            res = send_raw_json(Method::GET, &get_url, &headers, None) => res?,
        };
    }

    let results_url = batch
        .get("results_url")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{root}/messages/batches/{batch_id}/results"));
    let jsonl = send_raw_text(Method::GET, &results_url, &headers).await?;
    let outcomes = parse_anthropic_batch_results(items, &jsonl);
    Ok(VertexBatchRunResult::Completed {
        job_name: batch_id,
        outcomes,
    })
}

fn build_anthropic_batch_request(
    model_id: &str,
    options: &VertexBatchOptions,
    item: &VertexBatchItem,
) -> Value {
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
        .clamp(1, options.max_output_tokens.unwrap_or(64_000));

    let mut params = Map::new();
    params.insert("model".to_owned(), json!(model_id));
    params.insert("max_tokens".to_owned(), json!(max_tokens));
    if !item.system.trim().is_empty() {
        params.insert("system".to_owned(), json!(item.system));
    }
    let thinking_enabled = matches!(options.reasoning, Some(Reasoning::Effort(_)));
    if let Some(Reasoning::Effort(effort)) = options.reasoning {
        let budget = match effort {
            Effort::Minimal => 1_024,
            Effort::Low => 4_096,
            Effort::Medium => 8_192,
            Effort::High => 16_384,
            Effort::XHigh => 24_576,
            _ => 8_192,
        }
        .min(max_tokens.saturating_sub(1_024).max(1_024));
        if max_tokens > budget {
            params.insert(
                "thinking".to_owned(),
                json!({ "type": "enabled", "budget_tokens": budget }),
            );
        }
    }
    // Official Anthropic docs: temperature/top_p/top_k cannot be modified while thinking is enabled.
    if !thinking_enabled {
        if let Some(temp) = options.generation.temperature {
            params.insert("temperature".to_owned(), json!(temp.clamp(0.0, 1.0)));
        }
        if let Some(top_p) = options.generation.top_p {
            params.insert("top_p".to_owned(), json!(top_p));
        }
        if let Some(top_k) = options.generation.top_k {
            params.insert("top_k".to_owned(), json!(top_k));
        }
    }
    params.insert(
        "messages".to_owned(),
        json!([{ "role": "user", "content": content }]),
    );
    json!({
        "custom_id": item.id,
        "params": Value::Object(params),
    })
}

fn parse_anthropic_batch_results(
    items: &[VertexBatchItem],
    jsonl: &str,
) -> Vec<VertexBatchItemOutcome> {
    let by_id: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (item.id.as_str(), idx))
        .collect();
    let mut outcomes: Vec<Option<VertexBatchItemOutcome>> = vec![None; items.len()];
    for line in jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(row) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(idx) = row
            .get("custom_id")
            .and_then(Value::as_str)
            .and_then(|id| by_id.get(id).copied())
        else {
            continue;
        };
        let result = row.get("result");
        let kind = result
            .and_then(|r| r.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("errored");
        outcomes[idx] = Some(match kind {
            "succeeded" => {
                let message = result
                    .and_then(|r| r.get("message"))
                    .unwrap_or(&Value::Null);
                let text = message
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
                    let stop = message
                        .get("stop_reason")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    VertexBatchItemOutcome::Failed(format!(
                        "Claude returned empty text (stop_reason: {stop})"
                    ))
                } else {
                    let mut usage = Usage::default();
                    usage.input_tokens = message
                        .pointer("/usage/input_tokens")
                        .and_then(Value::as_u64);
                    usage.output_tokens = message
                        .pointer("/usage/output_tokens")
                        .and_then(Value::as_u64);
                    usage.cached_input_tokens = message
                        .pointer("/usage/cache_read_input_tokens")
                        .and_then(Value::as_u64);
                    VertexBatchItemOutcome::Ok { text, usage }
                }
            }
            "errored" => {
                let msg = result
                    .and_then(|r| {
                        r.pointer("/error/error/message")
                            .or_else(|| r.pointer("/error/message"))
                    })
                    .and_then(Value::as_str)
                    .unwrap_or("Anthropic batch item errored");
                VertexBatchItemOutcome::Failed(msg.to_owned())
            }
            other => VertexBatchItemOutcome::Failed(format!("Anthropic batch item {other}")),
        });
    }
    finalize_outcomes(items, outcomes, "Anthropic Message Batches")
}

// ---------------------------------------------------------------------------
// 3. OpenAI-compatible Batch API (OpenAI, Groq, xAI)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn run_openai_compat_batch_with_base<F, C>(
    label: &str,
    base_url: &str,
    api_key: &str,
    model_id: &str,
    max_requests: usize,
    max_bytes: usize,
    use_max_completion_tokens: bool,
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
    if items.len() > max_requests {
        bail!(
            "{label} Batch API supports at most {max_requests} requests per batch (got {})",
            items.len()
        );
    }
    let root = base_url.trim_end_matches('/');
    let mut jsonl = Vec::new();
    for item in items {
        let body = build_openai_chat_body(model_id, use_max_completion_tokens, options, item);
        let line = json!({
            "custom_id": item.id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body,
        });
        serde_json::to_writer(&mut jsonl, &line)?;
        jsonl.push(b'\n');
    }
    if jsonl.len() > max_bytes {
        bail!(
            "{label} Batch API JSONL input exceeds the {} MB file limit ({} bytes)",
            max_bytes / (1024 * 1024),
            jsonl.len()
        );
    }

    let auth = format!("Bearer {api_key}");
    let headers = [("authorization", auth.as_str())];
    let file_id = upload_batch_file_multipart(
        &format!("{root}/files"),
        &headers,
        &format!("koharu-batch-{}.jsonl", now_millis()),
        &jsonl,
    )
    .await
    .with_context(|| format!("failed to upload {label} batch input file"))?;

    let create_url = format!("{root}/batches");
    let create_body = serde_json::to_vec(&json!({
        "input_file_id": file_id,
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
    }))?;
    let created = send_raw_json(Method::POST, &create_url, &headers, Some(create_body)).await?;
    let batch_id = created
        .get("id")
        .and_then(Value::as_str)
        .with_context(|| format!("{label} Batch API response missing `id`"))?
        .to_owned();
    let get_url = format!("{root}/batches/{batch_id}");
    let cancel_url = format!("{root}/batches/{batch_id}/cancel");

    let mut cancel = std::pin::pin!(cancel);
    let mut poll_delay = initial_poll;
    let mut batch = created;

    loop {
        let status = batch
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("in_progress")
            .to_owned();
        let completed = batch
            .pointer("/request_counts/completed")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let failed = batch
            .pointer("/request_counts/failed")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total = batch
            .pointer("/request_counts/total")
            .and_then(Value::as_u64)
            .unwrap_or(items.len() as u64);

        match status.as_str() {
            "completed" => break,
            "cancelled" => return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id }),
            "failed" | "expired" => {
                let detail = batch
                    .pointer("/errors/data/0/message")
                    .or_else(|| batch.pointer("/error/message"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown batch error");
                bail!("{label} Batch API job `{batch_id}` ended with {status}: {detail}");
            }
            _ => {}
        }

        on_progress(VertexBatchProgress {
            job_name: batch_id.clone(),
            state: format!("{label} Batch: {status}"),
            completed,
            failed,
            total,
            poll_wait: poll_delay,
        });

        tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id });
            }
            () = tokio::time::sleep(poll_delay) => {}
        }
        poll_delay = (poll_delay * 2).min(max_poll);
        batch = tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id });
            }
            res = send_raw_json(Method::GET, &get_url, &headers, None) => res?,
        };
    }

    let mut combined_jsonl = String::new();
    if let Some(output_id) = batch
        .get("output_file_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let text = send_raw_text(
            Method::GET,
            &format!("{root}/files/{output_id}/content"),
            &headers,
        )
        .await?;
        combined_jsonl.push_str(&text);
        combined_jsonl.push('\n');
    }
    if let Some(error_id) = batch
        .get("error_file_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if let Ok(text) = send_raw_text(
            Method::GET,
            &format!("{root}/files/{error_id}/content"),
            &headers,
        )
        .await
        {
            combined_jsonl.push_str(&text);
        }
    }
    let outcomes = parse_openai_batch_jsonl(items, &combined_jsonl, label);
    Ok(VertexBatchRunResult::Completed {
        job_name: batch_id,
        outcomes,
    })
}

// ---------------------------------------------------------------------------
// 4. Mistral Batch API (`POST /v1/files` + `POST /v1/batch/jobs`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn run_mistral_batch_with_base<F, C>(
    base_url: &str,
    api_key: &str,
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
    let root = normalize_v1_root(base_url);
    let mut jsonl = Vec::new();
    for item in items {
        // Official Mistral Batch docs: model is set at job level; JSONL lines omit
        // `method`, `url`, and `model` and contain only `custom_id` + `body`.
        let mut body = build_openai_chat_body(model_id, false, options, item);
        if let Some(obj) = body.as_object_mut() {
            obj.remove("model");
        }
        let line = json!({
            "custom_id": item.id,
            "body": body,
        });
        serde_json::to_writer(&mut jsonl, &line)?;
        jsonl.push(b'\n');
    }

    let auth = format!("Bearer {api_key}");
    let headers = [("authorization", auth.as_str())];
    let file_id = upload_batch_file_multipart(
        &format!("{root}/files"),
        &headers,
        &format!("koharu-mistral-batch-{}.jsonl", now_millis()),
        &jsonl,
    )
    .await
    .context("failed to upload Mistral batch input file")?;

    let create_url = format!("{root}/batch/jobs");
    let create_body = serde_json::to_vec(&json!({
        "model": model_id,
        "endpoint": "/v1/chat/completions",
        "input_files": [file_id],
    }))?;
    let created = send_raw_json(Method::POST, &create_url, &headers, Some(create_body)).await?;
    let job_id = created
        .get("id")
        .and_then(Value::as_str)
        .context("Mistral Batch API response missing `id`")?
        .to_owned();
    let get_url = format!("{root}/batch/jobs/{job_id}");
    let cancel_url = format!("{root}/batch/jobs/{job_id}/cancel");

    let mut cancel = std::pin::pin!(cancel);
    let mut poll_delay = initial_poll;
    let mut job = created;

    loop {
        let status = job
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("QUEUED")
            .to_owned();
        let completed = job
            .get("succeeded_requests")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let failed = job
            .get("failed_requests")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total = job
            .get("total_requests")
            .and_then(Value::as_u64)
            .unwrap_or(items.len() as u64);

        match status.as_str() {
            "SUCCESS" | "SUCCEEDED" => break,
            "CANCELLED" | "CANCELED" => {
                return Ok(VertexBatchRunResult::Cancelled { job_name: job_id });
            }
            "FAILED" | "TIMEOUT_EXCEEDED" => {
                let detail = job
                    .pointer("/errors/0/message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Mistral batch error");
                bail!("Mistral Batch API job `{job_id}` ended with {status}: {detail}");
            }
            _ => {}
        }

        on_progress(VertexBatchProgress {
            job_name: job_id.clone(),
            state: format!("Mistral Batch: {status}"),
            completed,
            failed,
            total,
            poll_wait: poll_delay,
        });

        tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: job_id });
            }
            () = tokio::time::sleep(poll_delay) => {}
        }
        poll_delay = (poll_delay * 2).min(max_poll);
        job = tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: job_id });
            }
            res = send_raw_json(Method::GET, &get_url, &headers, None) => res?,
        };
    }

    let mut combined_jsonl = String::new();
    if let Some(output_id) = job
        .get("output_file")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let text = send_raw_text(
            Method::GET,
            &format!("{root}/files/{output_id}/content"),
            &headers,
        )
        .await?;
        combined_jsonl.push_str(&text);
        combined_jsonl.push('\n');
    }
    if let Some(error_id) = job
        .get("error_file")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if let Ok(text) = send_raw_text(
            Method::GET,
            &format!("{root}/files/{error_id}/content"),
            &headers,
        )
        .await
        {
            combined_jsonl.push_str(&text);
        }
    }
    let outcomes = parse_openai_batch_jsonl(items, &combined_jsonl, "Mistral Batch API");
    Ok(VertexBatchRunResult::Completed {
        job_name: job_id,
        outcomes,
    })
}

// ---------------------------------------------------------------------------
// 5. OpenRouter Batch API (`POST /api/v1/batches`)
// ---------------------------------------------------------------------------

/// Official OpenRouter Batch API payload with guaranteed field ordering:
/// `endpoint`, `model`, and `completion_window` must precede `requests` so
/// OpenRouter's streaming parser can validate routing before reading items.
#[derive(serde::Serialize)]
struct OpenRouterBatchPayload<'a> {
    endpoint: &'a str,
    model: &'a str,
    completion_window: &'a str,
    requests: Vec<OpenRouterBatchRequestItem<'a>>,
}

#[derive(serde::Serialize)]
struct OpenRouterBatchRequestItem<'a> {
    custom_id: &'a str,
    body: Value,
}

fn extract_api_error_message(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| {
            v.pointer("/error/message")
                .or_else(|| v.get("message"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| body.trim().to_owned())
}

/// Classifies OpenRouter `POST /batches` pre-job rejections that indicate the
/// selected model, account provider restrictions, or inputs are ineligible for
/// asynchronous batching (as opposed to auth, balance, rate-limit, or server
/// errors). Returns `Some((human_reason, cache_for_model))`.
fn classify_openrouter_batch_submit_error(
    status: StatusCode,
    body: &str,
) -> Option<(String, bool)> {
    let message = extract_api_error_message(body);
    let lower = message.to_ascii_lowercase();
    match status {
        StatusCode::NOT_FOUND => {
            let reason = if message.is_empty() {
                openrouter_live::REASON_ACCOUNT_PROVIDER_RESTRICTIONS.to_owned()
            } else {
                message
            };
            Some((reason, true))
        }
        StatusCode::BAD_REQUEST => {
            let model_ineligible = lower.contains(":batch")
                || lower.contains("batch endpoint")
                || lower.contains("does not support batch")
                || lower.contains("not support batch")
                || lower.contains("not supported in batch")
                || lower.contains("incompatible batch")
                || lower.contains("unknown batch model")
                || lower.contains("no batch")
                || lower.contains("provider restriction")
                || lower.contains("account provider")
                || lower.contains("no eligible")
                || lower.contains("byok");
            if model_ineligible {
                return Some((message, true));
            }
            let media_ineligible = lower.contains("data uri")
                || lower.contains("data-uri")
                || lower.contains("base64");
            if media_ineligible {
                return Some((message, false));
            }
            None
        }
        StatusCode::FORBIDDEN => {
            let blocked = lower.contains("provider")
                || lower.contains("model")
                || lower.contains("not allowed")
                || lower.contains("batch")
                || lower.contains("guardrail")
                || lower.contains("restriction")
                || lower.contains("not enabled");
            blocked.then_some((message, true))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_openrouter_batch_with_base<F, C>(
    base_url: &str,
    api_key: &str,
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
    if items.iter().any(|item| item.image_base64.is_some()) {
        return Err(BatchApiUnavailable {
            reason: "OpenRouter Batch API does not accept inline base64 page images (vision mode)."
                .to_owned(),
        }
        .into());
    }

    let root = base_url.trim_end_matches('/');
    let base_model = model_id.strip_suffix(":batch").unwrap_or(model_id);
    let requests: Vec<OpenRouterBatchRequestItem<'_>> = items
        .iter()
        .map(|item| OpenRouterBatchRequestItem {
            custom_id: item.id.as_str(),
            body: build_openai_chat_body(base_model, false, options, item),
        })
        .collect();
    let payload = OpenRouterBatchPayload {
        endpoint: "/v1/chat/completions",
        model: base_model,
        completion_window: "24h",
        requests,
    };
    let payload_bytes = serde_json::to_vec(&payload)?;
    if payload_bytes.len() > OPENROUTER_MAX_BYTES {
        bail!(
            "OpenRouter Batch API payload exceeds the 200 MB limit ({} bytes)",
            payload_bytes.len()
        );
    }

    let auth = format!("Bearer {api_key}");
    let headers = [("authorization", auth.as_str())];
    let create_url = format!("{root}/batches");
    let (status, text) =
        send_raw_json_response(Method::POST, &create_url, &headers, Some(payload_bytes)).await?;
    if !status.is_success() {
        if let Some((reason, cache_for_model)) =
            classify_openrouter_batch_submit_error(status, &text)
        {
            if cache_for_model {
                openrouter_live::record_batch_rejected(base_model, reason.clone());
            }
            return Err(BatchApiUnavailable { reason }.into());
        }
        bail!("Batch API answered {status}: {text}");
    }
    let created: Value = serde_json::from_str(&text)
        .with_context(|| format!("invalid JSON from {create_url}: {text}"))?;
    let batch_id = created
        .get("id")
        .and_then(Value::as_str)
        .context("OpenRouter Batch API response missing `id`")?
        .to_owned();
    let get_url = format!("{root}/batches/{batch_id}");
    let cancel_url = format!("{root}/batches/{batch_id}/cancel");

    let mut cancel = std::pin::pin!(cancel);
    let mut poll_delay = initial_poll;
    let mut batch = created;

    loop {
        let status = batch
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("in_progress")
            .to_owned();
        let completed = batch
            .pointer("/request_counts/completed")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let failed = batch
            .pointer("/request_counts/failed")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total = batch
            .pointer("/request_counts/total")
            .and_then(Value::as_u64)
            .unwrap_or(items.len() as u64);

        match status.as_str() {
            "completed" => break,
            "cancelled" | "canceled" => {
                return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id });
            }
            "failed" | "expired" => {
                let detail = batch
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown OpenRouter batch error");
                bail!("OpenRouter Batch API job `{batch_id}` ended with {status}: {detail}");
            }
            _ => {}
        }

        on_progress(VertexBatchProgress {
            job_name: batch_id.clone(),
            state: format!("OpenRouter Batch: {status}"),
            completed,
            failed,
            total,
            poll_wait: poll_delay,
        });

        tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id });
            }
            () = tokio::time::sleep(poll_delay) => {}
        }
        poll_delay = (poll_delay * 2).min(max_poll);
        batch = tokio::select! {
            () = &mut cancel => {
                let _ = cancel_raw(&cancel_url, &headers).await;
                return Ok(VertexBatchRunResult::Cancelled { job_name: batch_id });
            }
            res = send_raw_json(Method::GET, &get_url, &headers, None) => res?,
        };
    }

    let mut rows: Vec<Value> = batch
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    // Official OpenRouter Batch API docs: large batches paginate via
    // `GET /api/v1/batches/{id}/results?limit=500&cursor=...`.
    if rows.len() < items.len() {
        let mut cursor: Option<String> = None;
        loop {
            let mut results_url = format!("{root}/batches/{batch_id}/results?limit=500");
            if let Some(ref cur) = cursor {
                results_url.push_str("&cursor=");
                results_url.push_str(
                    &url::form_urlencoded::byte_serialize(cur.as_bytes()).collect::<String>(),
                );
            }
            let page = send_raw_json(Method::GET, &results_url, &headers, None).await?;
            if let Some(page_rows) = page
                .get("results")
                .or_else(|| page.get("data"))
                .and_then(Value::as_array)
            {
                rows.extend(page_rows.iter().cloned());
            }
            let has_more = page
                .get("has_more")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let next_cursor = page
                .get("next_cursor")
                .and_then(Value::as_str)
                .map(str::to_owned);
            if !has_more || next_cursor.is_none() {
                break;
            }
            cursor = next_cursor;
        }
    }

    let outcomes = parse_openai_batch_rows(items, &rows, "OpenRouter Batch API");
    Ok(VertexBatchRunResult::Completed {
        job_name: batch_id,
        outcomes,
    })
}

// ---------------------------------------------------------------------------
// Shared OpenAI-format payload & result parsing + HTTP helpers
// ---------------------------------------------------------------------------

fn build_openai_chat_body(
    model_id: &str,
    use_max_completion_tokens: bool,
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
    body.insert(
        "response_format".to_owned(),
        json!({ "type": "json_object" }),
    );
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
        let key = if use_max_completion_tokens {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        body.insert(key.to_owned(), json!(max_out));
    }
    if let Some(temp) = options.generation.temperature {
        body.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = options.generation.top_p {
        body.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(freq) = options.generation.frequency_penalty {
        body.insert("frequency_penalty".to_owned(), json!(freq));
    }
    if let Some(pres) = options.generation.presence_penalty {
        body.insert("presence_penalty".to_owned(), json!(pres));
    }
    if let Some(Reasoning::Effort(effort)) = options.reasoning {
        let level = match effort {
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "high",
            _ => "medium",
        };
        body.insert("reasoning_effort".to_owned(), json!(level));
    }
    Value::Object(body)
}

fn parse_openai_batch_jsonl(
    items: &[VertexBatchItem],
    jsonl: &str,
    label: &str,
) -> Vec<VertexBatchItemOutcome> {
    let rows: Vec<Value> = jsonl
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            (!trimmed.is_empty())
                .then(|| serde_json::from_str::<Value>(trimmed).ok())
                .flatten()
        })
        .collect();
    parse_openai_batch_rows(items, &rows, label)
}

fn parse_openai_batch_rows(
    items: &[VertexBatchItem],
    rows: &[Value],
    label: &str,
) -> Vec<VertexBatchItemOutcome> {
    let by_id: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (item.id.as_str(), idx))
        .collect();
    let mut outcomes: Vec<Option<VertexBatchItemOutcome>> = vec![None; items.len()];
    for row in rows {
        let Some(idx) = row
            .get("custom_id")
            .and_then(Value::as_str)
            .and_then(|id| by_id.get(id).copied())
        else {
            continue;
        };
        if let Some(err) = row.get("error").filter(|v| !v.is_null()) {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| err.to_string());
            outcomes[idx] = Some(VertexBatchItemOutcome::Failed(msg));
            continue;
        }
        let response = row.get("response").unwrap_or(&Value::Null);
        if let Some(code) = response.get("status_code").and_then(Value::as_u64)
            && !(200..300).contains(&code)
        {
            let msg = response
                .pointer("/body/error/message")
                .and_then(Value::as_str)
                .unwrap_or("request failed");
            outcomes[idx] = Some(VertexBatchItemOutcome::Failed(format!(
                "HTTP {code}: {msg}"
            )));
            continue;
        }
        let body = response.get("body").unwrap_or(response);
        let text = extract_openai_message_text(body);
        if text.trim().is_empty() {
            outcomes[idx] = Some(VertexBatchItemOutcome::Failed(format!(
                "{label} returned empty assistant content"
            )));
            continue;
        }
        let mut usage = Usage::default();
        usage.input_tokens = body.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
        usage.output_tokens = body
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64);
        usage.total_tokens = body.pointer("/usage/total_tokens").and_then(Value::as_u64);
        usage.cached_input_tokens = body
            .pointer("/usage/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64);
        outcomes[idx] = Some(VertexBatchItemOutcome::Ok { text, usage });
    }
    finalize_outcomes(items, outcomes, label)
}

fn extract_openai_message_text(body: &Value) -> String {
    match body.pointer("/choices/0/message/content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<String>(),
        _ => String::new(),
    }
}

fn finalize_outcomes(
    items: &[VertexBatchItem],
    outcomes: Vec<Option<VertexBatchItemOutcome>>,
    label: &str,
) -> Vec<VertexBatchItemOutcome> {
    outcomes
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| {
            slot.unwrap_or_else(|| {
                VertexBatchItemOutcome::Failed(format!(
                    "{label} did not return a result for `{}`",
                    items[idx].id
                ))
            })
        })
        .collect()
}

fn normalize_v1_root(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/v1") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/v1")
    }
}

fn parse_json_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
}

fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

async fn upload_batch_file_multipart(
    url: &str,
    headers: &[(&str, &str)],
    filename: &str,
    jsonl: &[u8],
) -> Result<String> {
    let boundary = format!("----koharu-batch-{}", now_millis());
    let mut body = Vec::with_capacity(jsonl.len() + 512);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/jsonl\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(jsonl);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let client = reqwest()?;
    let mut req = client
        .post(url)
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .timeout(REQUEST_TIMEOUT);
    for &(name, value) in headers {
        req = req.header(
            HeaderName::from_bytes(name.as_bytes())?,
            HeaderValue::from_str(value)?,
        );
    }
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("batch file upload answered {status}: {text}");
    }
    let json: Value =
        serde_json::from_str(&text).context("batch file upload response was not valid JSON")?;
    json.get("id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .context("batch file upload response missing `id`")
}

async fn send_raw_json_response(
    method: Method,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> Result<(StatusCode, String)> {
    let client = reqwest()?;
    let mut req = client.request(method, url).timeout(REQUEST_TIMEOUT);
    for &(name, value) in headers {
        req = req.header(
            HeaderName::from_bytes(name.as_bytes())?,
            HeaderValue::from_str(value)?,
        );
    }
    if let Some(bytes) = body {
        req = req.header(CONTENT_TYPE, "application/json").body(bytes);
    }
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    Ok((status, text))
}

async fn send_raw_json(
    method: Method,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> Result<Value> {
    let (status, text) = send_raw_json_response(method, url, headers, body).await?;
    if !status.is_success() {
        bail!("Batch API answered {status}: {text}");
    }
    serde_json::from_str(&text).with_context(|| format!("invalid JSON from {url}: {text}"))
}

async fn send_raw_text(method: Method, url: &str, headers: &[(&str, &str)]) -> Result<String> {
    let client = reqwest()?;
    let mut req = client.request(method, url).timeout(REQUEST_TIMEOUT);
    for &(name, value) in headers {
        req = req.header(
            HeaderName::from_bytes(name.as_bytes())?,
            HeaderValue::from_str(value)?,
        );
    }
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("Batch API download answered {status}: {text}");
    }
    Ok(text)
}

async fn cancel_raw(url: &str, headers: &[(&str, &str)]) -> Result<()> {
    let client = reqwest()?;
    let mut req = client.post(url).timeout(CANCEL_TIMEOUT);
    for &(name, value) in headers {
        req = req.header(
            HeaderName::from_bytes(name.as_bytes())?,
            HeaderValue::from_str(value)?,
        );
    }
    let _ = req.send().await;
    Ok(())
}

async fn send_gemini_json(
    http: &Http,
    method: Method,
    url: &str,
    api_key: Option<&str>,
    body: Option<&Value>,
) -> Result<Value> {
    let mut builder = http::Request::builder().method(method).uri(url);
    if body.is_some() {
        builder = builder.header(CONTENT_TYPE, "application/json");
    }
    if let Some(key) = api_key {
        builder = builder.header("x-goog-api-key", key);
    }
    let (parts, ()) = builder.body(())?.into_parts();
    let parts = http.authorized(parts).await?;
    let client = reqwest()?;
    let mut req = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .timeout(REQUEST_TIMEOUT);
    if let Some(value) = body {
        req = req.body(serde_json::to_vec(value)?);
    }
    let resp = req.send().await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("Gemini Batch API answered {status}: {text}");
    }
    serde_json::from_str(&text).with_context(|| format!("invalid JSON from {url}: {text}"))
}

async fn send_gemini_text(
    http: &Http,
    method: Method,
    url: &str,
    api_key: Option<&str>,
) -> Result<String> {
    let mut builder = http::Request::builder().method(method).uri(url);
    if let Some(key) = api_key {
        builder = builder.header("x-goog-api-key", key);
    }
    let (parts, ()) = builder.body(())?.into_parts();
    let parts = http.authorized(parts).await?;
    let client = reqwest()?;
    let resp = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("Gemini Batch API download answered {status}: {text}");
    }
    Ok(text)
}

async fn cancel_gemini_batch(http: &Http, url: &str, api_key: Option<&str>) -> Result<()> {
    let mut builder = http::Request::post(url);
    if let Some(key) = api_key {
        builder = builder.header("x-goog-api-key", key);
    }
    let (parts, ()) = builder.body(())?.into_parts();
    let parts = http.authorized(parts).await?;
    let client = reqwest()?;
    let resp = client
        .request(parts.method, parts.uri.to_string())
        .headers(parts.headers)
        .timeout(CANCEL_TIMEOUT)
        .send()
        .await?;
    if resp.status() != StatusCode::OK {
        tracing::debug!(status = %resp.status(), "Gemini Batch cancel returned non-200");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    use super::*;
    use crate::{GenerationSettings, SafetyFilter};

    async fn mock_server<F>(handler: F) -> String
    where
        F: Fn(&str, &str, &str) -> (u16, &'static str, String) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end = loop {
                        let n = socket.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let content_len = head
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    while buf.len() - header_end < content_len {
                        let n = socket.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let req_line = head.lines().next().unwrap_or("");
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");
                    let body = String::from_utf8_lossy(&buf[header_end..]).to_string();
                    let (status, content_type, resp_body) = handler(method, path, &body);
                    let resp = format!(
                        "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });
        format!("http://127.0.0.1:{}", addr.port())
    }

    fn sample_items() -> Vec<VertexBatchItem> {
        vec![
            VertexBatchItem {
                id: "page-0".to_owned(),
                keys: vec!["p0001_01".to_owned()],
                system: "Translate to English".to_owned(),
                prompt: r#"{"p0001_01":"こんにちは"}"#.to_owned(),
                image_base64: None,
                response_schema: None,
            },
            VertexBatchItem {
                id: "page-1".to_owned(),
                keys: vec!["p0002_01".to_owned()],
                system: "Translate to English".to_owned(),
                prompt: r#"{"p0002_01":"さようなら"}"#.to_owned(),
                image_base64: None,
                response_schema: None,
            },
        ]
    }

    fn sample_options(model_reference: &str) -> VertexBatchOptions {
        VertexBatchOptions {
            model_reference: model_reference.to_owned(),
            reasoning: None,
            generation: GenerationSettings::default(),
            safety_filter: SafetyFilter::Default,
            max_output_tokens: Some(4096),
        }
    }

    #[test]
    fn capability_matrix_matches_official_provider_docs() {
        assert!(
            batch_api_capability_static("vertexai", "gemini-4-neon", Some(false), None).supported
        );
        assert!(
            !batch_api_capability_static("vertexai", "gemini-4-neon", Some(true), None).supported
        );
        // Official Vertex AI MaaS batch support: only gpt-oss 120B and Meta Llama,
        // and only on single-region locations (never `global` / `us` / `eu`).
        assert!(
            !batch_api_capability_static(
                "vertexai",
                "deepseek-ai/deepseek-v4.1-flash-maas",
                Some(false),
                None,
            )
            .supported
        );
        assert!(
            !batch_api_capability_with_location(
                "vertexai",
                "deepseek-ai/deepseek-v4.1-flash-maas",
                Some(false),
                Some("us-central1"),
                None,
            )
            .supported
        );
        assert!(
            !batch_api_capability_with_location(
                "vertexai",
                "openai/gpt-oss-120b-maas",
                Some(false),
                Some("global"),
                None,
            )
            .supported
        );
        assert!(
            batch_api_capability_with_location(
                "vertexai",
                "openai/gpt-oss-120b-maas",
                Some(false),
                Some("us-central1"),
                None,
            )
            .supported
        );
        assert!(
            batch_api_capability_with_location(
                "vertexai",
                "meta/llama-4-maverick-17b-128e-instruct-maas",
                Some(false),
                Some("us-east5"),
                None,
            )
            .supported
        );
        assert!(
            !batch_api_capability_with_location(
                "vertexai",
                "claude-sonnet-4-6@default",
                Some(false),
                Some("global"),
                None,
            )
            .supported
        );
        assert!(
            batch_api_capability_with_location(
                "vertexai",
                "claude-sonnet-4-6@default",
                Some(false),
                Some("us-east5"),
                None,
            )
            .supported
        );
        assert!(
            batch_api_capability_with_location(
                "vertexai",
                "gemini-3.8-flash",
                Some(false),
                Some("global"),
                None,
            )
            .supported
        );
        assert!(
            batch_api_capability_static("gcp.gemini", "gemini-3.8-flash", Some(false), None)
                .supported
        );
        assert!(
            batch_api_capability_static("anthropic", "claude-sonnet-4-6", None, None).supported
        );
        assert!(batch_api_capability_static("openai", "gpt-5", None, None).supported);
        assert!(
            batch_api_capability_static("openrouter", "openai/gpt-5", None, Some(true)).supported
        );
        assert!(
            !batch_api_capability_static("openrouter", "some/non-batch-model", None, Some(false))
                .supported
        );
        assert!(
            batch_api_capability_static("groq", "llama-3.3-70b-versatile", None, None).supported
        );
        assert!(
            batch_api_capability_static("mistral", "mistral-large-latest", None, None).supported
        );
        assert!(batch_api_capability_static("xai", "grok-4", None, None).supported);
        assert!(!batch_api_capability_static("deepseek", "deepseek-chat", None, None).supported);
        assert!(!batch_api_capability_static("koharu", "index-translate-9b", None, None).supported);
    }

    #[tokio::test]
    async fn anthropic_message_batches_end_to_end() {
        let polls = Arc::new(Mutex::new(0usize));
        let polls_clone = Arc::clone(&polls);
        let base_holder = Arc::new(Mutex::new(String::new()));
        let base_clone = Arc::clone(&base_holder);
        let base = mock_server(move |method, path, _body| match (method, path) {
            ("POST", "/v1/messages/batches") => (
                200,
                "application/json",
                json!({
                    "id": "msgbatch_1",
                    "processing_status": "in_progress",
                    "request_counts": { "processing": 2, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0 }
                })
                .to_string(),
            ),
            ("GET", "/v1/messages/batches/msgbatch_1") => {
                *polls_clone.lock().unwrap() += 1;
                let url = format!("{}/v1/messages/batches/msgbatch_1/results", base_clone.lock().unwrap());
                (
                    200,
                    "application/json",
                    json!({
                        "id": "msgbatch_1",
                        "processing_status": "ended",
                        "results_url": url,
                        "request_counts": { "processing": 0, "succeeded": 2, "errored": 0, "canceled": 0, "expired": 0 }
                    })
                    .to_string(),
                )
            }
            ("GET", "/v1/messages/batches/msgbatch_1/results") => {
                let l1 = json!({
                    "custom_id": "page-1",
                    "result": {
                        "type": "succeeded",
                        "message": { "content": [{"type": "text", "text": r#"{"p0002_01":"Goodbye"}"#}], "usage": { "input_tokens": 10, "output_tokens": 5 } }
                    }
                });
                let l2 = json!({
                    "custom_id": "page-0",
                    "result": {
                        "type": "succeeded",
                        "message": { "content": [{"type": "text", "text": r#"{"p0001_01":"Hello"}"#}], "usage": { "input_tokens": 11, "output_tokens": 6 } }
                    }
                });
                (200, "application/x-jsonl", format!("{l1}\n{l2}\n"))
            }
            _ => (404, "text/plain", format!("unexpected {method} {path}")),
        })
        .await;
        *base_holder.lock().unwrap() = base.clone();

        let res = run_anthropic_batch_with_base(
            &base,
            "sk-ant-test",
            "claude-sonnet-4-6",
            &sample_options("anthropic/claude-sonnet-4-6"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap();
        match res {
            VertexBatchRunResult::Completed { outcomes, .. } => {
                assert_eq!(outcomes.len(), 2);
                assert!(
                    matches!(&outcomes[0], VertexBatchItemOutcome::Ok { text, .. } if text.contains("Hello"))
                );
                assert!(
                    matches!(&outcomes[1], VertexBatchItemOutcome::Ok { text, .. } if text.contains("Goodbye"))
                );
            }
            _ => panic!("expected completed"),
        }
    }

    #[tokio::test]
    async fn openrouter_batch_api_inline_and_paginated_results() {
        let base = mock_server(move |method, path, _body| match (method, path) {
            ("POST", "/batches") => (
                202,
                "application/json",
                json!({
                    "id": "or_batch_1",
                    "status": "in_progress",
                    "request_counts": { "total": 2, "completed": 0, "failed": 0 }
                })
                .to_string(),
            ),
            ("GET", "/batches/or_batch_1") => (
                200,
                "application/json",
                json!({
                    "id": "or_batch_1",
                    "status": "completed",
                    "request_counts": { "total": 2, "completed": 2, "failed": 0 },
                    "results": [
                        { "custom_id": "page-1", "response": { "status_code": 200, "body": { "choices": [{ "message": { "content": r#"{"p0002_01":"Bye"}"# } }], "usage": { "prompt_tokens": 12, "completion_tokens": 4 } } } },
                        { "custom_id": "page-0", "response": { "status_code": 200, "body": { "choices": [{ "message": { "content": r#"{"p0001_01":"Hi"}"# } }], "usage": { "prompt_tokens": 10, "completion_tokens": 3 } } } }
                    ]
                })
                .to_string(),
            ),
            _ => (404, "text/plain", format!("unexpected {method} {path}")),
        })
        .await;

        let res = run_openrouter_batch_with_base(
            &base,
            "sk-or-test",
            "openai/gpt-5",
            &sample_options("openrouter/openai/gpt-5"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap();
        match res {
            VertexBatchRunResult::Completed { outcomes, .. } => {
                assert!(
                    matches!(&outcomes[0], VertexBatchItemOutcome::Ok { text, .. } if text.contains("Hi"))
                );
                assert!(
                    matches!(&outcomes[1], VertexBatchItemOutcome::Ok { text, .. } if text.contains("Bye"))
                );
            }
            _ => panic!("expected completed"),
        }
    }

    #[tokio::test]
    async fn openrouter_batch_submit_rejections_return_unavailable_and_cache() {
        let captured_body = Arc::new(Mutex::new(String::new()));
        let captured_clone = Arc::clone(&captured_body);
        let base = mock_server(move |method, path, body| match (method, path) {
            ("POST", "/batches") => {
                *captured_clone.lock().unwrap() = body.to_owned();
                let parsed: Value = serde_json::from_str(body).unwrap_or_default();
                let model = parsed.get("model").and_then(Value::as_str).unwrap_or("");
                match model {
                    "deepseek/test-v4.1-flash-restricted" => (
                        404,
                        "application/json",
                        json!({
                            "error": {
                                "message": "Model 'deepseek/test-v4.1-flash-restricted' does not have an eligible :batch endpoint matching the account provider restrictions.",
                                "code": 404
                            }
                        })
                        .to_string(),
                    ),
                    "~deepseek/test-flash-latest-no-batch" => (
                        400,
                        "application/json",
                        json!({
                            "error": {
                                "message": "Model '~deepseek/test-flash-latest-no-batch' does not have a :batch endpoint.",
                                "code": 400
                            }
                        })
                        .to_string(),
                    ),
                    "openai/test-billing-error" => (
                        402,
                        "application/json",
                        json!({
                            "error": {
                                "message": "Insufficient credits.",
                                "code": 402
                            }
                        })
                        .to_string(),
                    ),
                    _ => (500, "text/plain", "unexpected".to_owned()),
                }
            }
            _ => (404, "text/plain", format!("unexpected {method} {path}")),
        })
        .await;

        // 1. 404 account provider restrictions -> BatchApiUnavailable + cached unsupported
        let err_404 = run_openrouter_batch_with_base(
            &base,
            "sk-or-test",
            "deepseek/test-v4.1-flash-restricted",
            &sample_options("openrouter/deepseek/test-v4.1-flash-restricted"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap_err();
        assert!(err_404.is::<BatchApiUnavailable>());
        assert!(
            err_404
                .to_string()
                .contains("account provider restrictions")
        );
        // Verify OpenRouter streaming field order: `endpoint`, `model`, `completion_window` precede `requests`.
        let raw = captured_body.lock().unwrap().clone();
        let req_pos = raw.find("\"requests\"").expect("requests key");
        assert!(raw.find("\"endpoint\"").unwrap() < req_pos);
        assert!(raw.find("\"model\"").unwrap() < req_pos);
        assert!(raw.find("\"completion_window\"").unwrap() < req_pos);
        let cap_404 = batch_api_capability_sync("openrouter/deepseek/test-v4.1-flash-restricted");
        assert!(!cap_404.supported);
        assert!(
            cap_404
                .unavailable_reason
                .as_deref()
                .unwrap_or("")
                .contains("account provider restrictions")
        );

        // 2. 400 no :batch endpoint -> BatchApiUnavailable + cached unsupported
        let err_400 = run_openrouter_batch_with_base(
            &base,
            "sk-or-test",
            "~deepseek/test-flash-latest-no-batch",
            &sample_options("openrouter/~deepseek/test-flash-latest-no-batch"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap_err();
        assert!(err_400.is::<BatchApiUnavailable>());
        assert!(
            err_400
                .to_string()
                .contains("does not have a :batch endpoint")
        );
        let cap_400 = batch_api_capability_sync("openrouter/~deepseek/test-flash-latest-no-batch");
        assert!(!cap_400.supported);

        // 3. 402 Insufficient credits -> hard error (NOT BatchApiUnavailable)
        let err_402 = run_openrouter_batch_with_base(
            &base,
            "sk-or-test",
            "openai/test-billing-error",
            &sample_options("openrouter/openai/test-billing-error"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap_err();
        assert!(!err_402.is::<BatchApiUnavailable>());
        assert!(err_402.to_string().contains("402"));

        // 4. Inline base64 vision images on OpenRouter -> immediate BatchApiUnavailable
        let mut vision_items = sample_items();
        vision_items[0].image_base64 = Some("AAAA".to_owned());
        let err_vision = run_openrouter_batch_with_base(
            &base,
            "sk-or-test",
            "openai/gpt-5",
            &sample_options("openrouter/openai/gpt-5"),
            &vision_items,
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap_err();
        assert!(err_vision.is::<BatchApiUnavailable>());
        assert!(err_vision.to_string().contains("base64"));
    }

    #[tokio::test]
    async fn openai_and_mistral_batch_apis_upload_poll_and_correlate() {
        let base = mock_server(move |method, path, _body| match (method, path) {
            ("POST", "/files") => (200, "application/json", json!({ "id": "file_1" }).to_string()),
            ("POST", "/batches") => (
                200,
                "application/json",
                json!({ "id": "batch_1", "status": "in_progress", "request_counts": { "total": 2, "completed": 0, "failed": 0 } }).to_string(),
            ),
            ("GET", "/batches/batch_1") => (
                200,
                "application/json",
                json!({ "id": "batch_1", "status": "completed", "output_file_id": "file_out" }).to_string(),
            ),
            ("POST", "/v1/files") => (200, "application/json", json!({ "id": "mfile_1" }).to_string()),
            ("POST", "/v1/batch/jobs") => (
                200,
                "application/json",
                json!({ "id": "mjob_1", "status": "RUNNING", "total_requests": 2 }).to_string(),
            ),
            ("GET", "/v1/batch/jobs/mjob_1") => (
                200,
                "application/json",
                json!({ "id": "mjob_1", "status": "SUCCESS", "output_file": "file_out" }).to_string(),
            ),
            ("GET", "/files/file_out/content") | ("GET", "/v1/files/file_out/content") => {
                let l1 = json!({
                    "custom_id": "page-0",
                    "response": { "status_code": 200, "body": { "choices": [{ "message": { "content": r#"{"p0001_01":"Hello"}"# } }] } }
                });
                let l2 = json!({
                    "custom_id": "page-1",
                    "response": { "status_code": 200, "body": { "choices": [{ "message": { "content": r#"{"p0002_01":"Goodbye"}"# } }] } }
                });
                (200, "application/x-jsonl", format!("{l1}\n{l2}\n"))
            }
            _ => (404, "text/plain", format!("unexpected {method} {path}")),
        })
        .await;

        let openai_res = run_openai_compat_batch_with_base(
            "OpenAI",
            &base,
            "sk-test",
            "gpt-5",
            OPENAI_MAX_REQUESTS,
            OPENAI_MAX_BYTES,
            true,
            &sample_options("openai/gpt-5"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap();
        assert!(
            matches!(openai_res, VertexBatchRunResult::Completed { outcomes, .. } if outcomes.len() == 2)
        );

        let mistral_res = run_mistral_batch_with_base(
            &base,
            "ms-test",
            "mistral-large-latest",
            &sample_options("mistral/mistral-large-latest"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap();
        assert!(
            matches!(mistral_res, VertexBatchRunResult::Completed { outcomes, .. } if outcomes.len() == 2)
        );
    }

    #[tokio::test]
    async fn gemini_developer_batch_inline_end_to_end() {
        let base = mock_server(move |method, path, _body| match (method, path) {
            ("POST", "/v1beta/models/gemini-3.8-flash:batchGenerateContent") => (
                200,
                "application/json",
                json!({
                    "name": "batches/gbatch_1",
                    "done": false,
                    "metadata": { "state": "BATCH_STATE_RUNNING" }
                })
                .to_string(),
            ),
            ("GET", "/v1beta/batches/gbatch_1") => (
                200,
                "application/json",
                json!({
                    "name": "batches/gbatch_1",
                    "done": true,
                    "metadata": { "state": "BATCH_STATE_SUCCEEDED" },
                    "response": {
                        "inlinedResponses": {
                            "inlinedResponses": [
                                {
                                    "metadata": { "key": "page-0" },
                                    "response": { "candidates": [{ "content": { "parts": [{ "text": r#"{"p0001_01":"Hello"}"# }] } }] }
                                },
                                {
                                    "metadata": { "key": "page-1" },
                                    "response": { "candidates": [{ "content": { "parts": [{ "text": r#"{"p0002_01":"Goodbye"}"# }] } }] }
                                }
                            ]
                        }
                    }
                })
                .to_string(),
            ),
            _ => (404, "text/plain", format!("unexpected {method} {path}")),
        })
        .await;

        let res = run_gemini_developer_batch_with_base(
            &Http::default(),
            &base,
            Some("AIzaTest"),
            "gemini-3.8-flash",
            &sample_options("gcp.gemini/gemini-3.8-flash"),
            &sample_items(),
            Duration::from_millis(5),
            Duration::from_millis(10),
            |_| {},
            std::future::pending(),
        )
        .await
        .unwrap();
        match res {
            VertexBatchRunResult::Completed { outcomes, .. } => {
                assert!(
                    matches!(&outcomes[0], VertexBatchItemOutcome::Ok { text, .. } if text.contains("Hello"))
                );
                assert!(
                    matches!(&outcomes[1], VertexBatchItemOutcome::Ok { text, .. } if text.contains("Goodbye"))
                );
            }
            _ => panic!("expected completed"),
        }
    }
}

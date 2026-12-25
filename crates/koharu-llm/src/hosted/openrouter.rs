//! OpenRouter live model listing: reads `/api/v1/models/user` (falling back
//! to `/api/v1/models`) so newly released models immediately report live
//! context/output limits, reasoning effort levels, supported sampling
//! parameters, default sampling values, modalities, pricing, and account-aware
//! `:batch` endpoint availability.

use std::{
    collections::{HashMap, HashSet},
    sync::{OnceLock, RwLock},
    time::Duration,
};

use anyhow::{Context as _, Result, bail};
use rig_core::{
    catalog::Catalog,
    providers::{openrouter, registry::ProviderId},
};
use serde_json::Value;

use super::{base_url as configured_base_url, batch_api, catalog, key, reqwest, unlisted};
use crate::{Model, ModelSampling, canonical_reasoning_levels};

pub(super) use openrouter::PROVIDER_NAME;

const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
const LIST_TIMEOUT: Duration = Duration::from_secs(12);
const BATCH_LIST_TIMEOUT: Duration = Duration::from_secs(6);

pub(super) const REASON_NO_BATCH_ENDPOINT: &str =
    "This OpenRouter model does not have an official :batch endpoint.";
pub(super) const REASON_ACCOUNT_PROVIDER_RESTRICTIONS: &str = "This OpenRouter model has no eligible :batch endpoint matching your OpenRouter account provider restrictions.";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BatchSupport {
    Supported,
    Unsupported(String),
}

#[derive(Clone, Debug, Default)]
struct BatchCache {
    loaded: bool,
    eligible: HashSet<String>,
    catalog: HashSet<String>,
    runtime_rejected: HashMap<String, String>,
}

impl BatchCache {
    fn lookup(&self, model_id: &str) -> Option<BatchSupport> {
        let base = normalize_base_id(model_id);
        if let Some(reason) = self.runtime_rejected.get(&base) {
            return Some(BatchSupport::Unsupported(reason.clone()));
        }
        if !self.loaded {
            return None;
        }
        if self.eligible.contains(&base) {
            Some(BatchSupport::Supported)
        } else if self.catalog.contains(&base) {
            Some(BatchSupport::Unsupported(
                REASON_ACCOUNT_PROVIDER_RESTRICTIONS.to_owned(),
            ))
        } else {
            Some(BatchSupport::Unsupported(
                REASON_NO_BATCH_ENDPOINT.to_owned(),
            ))
        }
    }

    fn update_from_catalog(
        &mut self,
        from_user_endpoint: bool,
        user_batch_ids: HashSet<String>,
        catalog_batch_ids: Option<HashSet<String>>,
    ) {
        let catalog = match catalog_batch_ids {
            Some(mut cat) => {
                cat.extend(user_batch_ids.iter().cloned());
                cat
            }
            None => user_batch_ids.clone(),
        };
        // If `/models/user` returned eligible `:batch` entries, trust it as the
        // exact account-filtered set. If `/models/user` returned no `:batch`
        // entries (either because all batch providers are restricted or because
        // the endpoint omitted `:batch` rows), fall back to the verified catalog
        // `:batch` set (`catalog`) — never non-batch models — and let runtime
        // submission handle any account-wide batch restriction cleanly.
        let eligible = if from_user_endpoint && !user_batch_ids.is_empty() {
            user_batch_ids
        } else {
            catalog.clone()
        };
        self.eligible = eligible;
        self.catalog = catalog;
        self.loaded = true;
    }
}

static BATCH_CACHE: OnceLock<RwLock<BatchCache>> = OnceLock::new();

fn batch_cache() -> &'static RwLock<BatchCache> {
    BATCH_CACHE.get_or_init(|| RwLock::new(BatchCache::default()))
}

pub(super) fn normalize_base_id(model_id: &str) -> String {
    let trimmed = model_id.trim();
    trimmed
        .strip_suffix(":batch")
        .unwrap_or(trimmed)
        .to_ascii_lowercase()
}

/// Returns whether OpenRouter's live catalog (or a runtime submission
/// rejection) has determined Batch API support for `model_id`, or `None` if
/// not yet fetched.
pub(super) fn cached_batch_support_detail(model_id: &str) -> Option<BatchSupport> {
    let guard = batch_cache().read().ok()?;
    guard.lookup(model_id)
}

/// Records that `POST /api/v1/batches` rejected `model_id` as ineligible for
/// OpenRouter's Batch API (e.g. no `:batch` endpoint or account provider
/// restrictions), so subsequent capability checks and UI immediately reflect
/// the exact OpenRouter reason.
pub(super) fn record_batch_rejected(model_id: &str, reason: impl Into<String>) {
    if let Ok(mut guard) = batch_cache().write() {
        let base = normalize_base_id(model_id);
        guard.eligible.remove(&base);
        guard.runtime_rejected.insert(base, reason.into());
    }
}

/// Clears cached OpenRouter `:batch` eligibility and runtime rejection
/// overrides (e.g. when updating the OpenRouter API key or explicitly
/// refreshing models after changing OpenRouter provider settings).
pub(super) fn clear_batch_cache() {
    if let Ok(mut guard) = batch_cache().write() {
        *guard = BatchCache::default();
    }
}

/// Live asynchronous OpenRouter Batch API support lookup for `model_id`.
/// Fast-paths when the live cache is already populated (or the model was
/// rejected at runtime); otherwise fetches OpenRouter's `/models/user` and
/// `/models?endpoints=/api/v1/batches` endpoints once to populate the cache.
pub(super) async fn batch_support(model_id: &str) -> Option<BatchSupport> {
    if let Some(cached) = cached_batch_support_detail(model_id) {
        return Some(cached);
    }
    let api_key = key(PROVIDER_NAME).await.ok()??;
    let base = configured_base_url(PROVIDER_NAME).ok().flatten();
    let root = base
        .as_deref()
        .unwrap_or(DEFAULT_BASE_URL)
        .trim_end_matches('/');
    refresh_batch_cache_with_base(root, &api_key).await;
    cached_batch_support_detail(model_id)
}

fn is_batch_row(row: &Value) -> bool {
    let id_is_batch = row
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|id| id.ends_with(":batch"));
    let endpoint_is_batch = row
        .get("endpoints")
        .and_then(Value::as_array)
        .is_some_and(|eps| {
            eps.iter()
                .filter_map(Value::as_str)
                .any(|ep| ep == "/api/v1/batches" || ep.ends_with("/batches"))
        });
    id_is_batch || endpoint_is_batch
}

/// `:batch` catalog rows only serve `/api/v1/batches` (never
/// `/api/v1/chat/completions`), so they inform batch capability on their base
/// model instead of appearing as duplicate chat models that fail in real-time
/// mode.
fn is_batch_only_row(row: &Value) -> bool {
    if let Some(eps) = row.get("endpoints").and_then(Value::as_array)
        && !eps.is_empty()
    {
        let has_chat = eps
            .iter()
            .filter_map(Value::as_str)
            .any(|ep| ep == "/api/v1/chat/completions" || ep.ends_with("/chat/completions"));
        let has_batch = eps
            .iter()
            .filter_map(Value::as_str)
            .any(|ep| ep == "/api/v1/batches" || ep.ends_with("/batches"));
        return has_batch && !has_chat;
    }
    row.get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|id| id.ends_with(":batch"))
}

fn extract_batch_model_ids(body: &Value) -> Option<HashSet<String>> {
    let rows = body.get("data").and_then(Value::as_array)?;
    let mut set = HashSet::new();
    for row in rows {
        if !is_batch_row(row) {
            continue;
        }
        if let Some(id) = row.get("id").and_then(Value::as_str).map(str::trim)
            && !id.is_empty()
        {
            set.insert(normalize_base_id(id));
        }
    }
    Some(set)
}

async fn fetch_user_models_json(root: &str, api_key: &str, timeout: Duration) -> Option<Value> {
    let url = format!("{root}/models/user");
    let response = reqwest()
        .ok()?
        .get(&url)
        .bearer_auth(api_key)
        .timeout(timeout)
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let body: Value = response.json().await.ok()?;
    body.get("data")
        .and_then(Value::as_array)
        .filter(|rows| !rows.is_empty())?;
    Some(body)
}

async fn fetch_catalog_batch_model_ids(root: &str, api_key: &str) -> Option<HashSet<String>> {
    // Official OpenRouter REST API filter: `endpoints=/api/v1/batches`.
    // Also filter rows locally via `is_batch_row` so gateways that ignore
    // the query parameter can never mark non-batch models as batch-capable.
    let url = format!("{root}/models?endpoints=%2Fapi%2Fv1%2Fbatches");
    let response = reqwest()
        .ok()?
        .get(&url)
        .bearer_auth(api_key)
        .timeout(BATCH_LIST_TIMEOUT)
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let body: Value = response.json().await.ok()?;
    extract_batch_model_ids(&body)
}

async fn refresh_batch_cache_with_base(root: &str, api_key: &str) {
    let (user_body, catalog_batch_ids) = tokio::join!(
        fetch_user_models_json(root, api_key, BATCH_LIST_TIMEOUT),
        fetch_catalog_batch_model_ids(root, api_key),
    );
    let from_user = user_body.is_some();
    let user_batch_ids = user_body
        .as_ref()
        .and_then(extract_batch_model_ids)
        .unwrap_or_default();
    if !from_user && catalog_batch_ids.is_none() {
        return;
    }
    if let Ok(mut guard) = batch_cache().write() {
        guard.update_from_catalog(from_user, user_batch_ids, catalog_batch_ids);
    }
}

async fn fetch_models_payload(root: &str, api_key: &str) -> Result<(Value, bool)> {
    // Prefer `/models/user` so the catalog reflects the caller's OpenRouter
    // account provider preferences, privacy settings, and guardrails.
    if let Some(body) = fetch_user_models_json(root, api_key, LIST_TIMEOUT).await {
        return Ok((body, true));
    }
    let url = format!("{root}/models");
    let response = reqwest()?
        .get(&url)
        .bearer_auth(api_key)
        .timeout(LIST_TIMEOUT)
        .send()
        .await
        .context("couldn't reach OpenRouter's /models endpoint")?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        bail!("OpenRouter /models answered {status}: {body}");
    }
    let body: Value = response
        .json()
        .await
        .context("OpenRouter /models response was not valid JSON")?;
    Ok((body, false))
}

async fn models_with_base(
    root: &str,
    api_key: &str,
    live_catalog: &Catalog,
    target_cache: &RwLock<BatchCache>,
) -> Result<(Vec<Model>, BatchCache)> {
    let (payload_res, live_catalog_batch_ids) = tokio::join!(
        fetch_models_payload(root, api_key),
        fetch_catalog_batch_model_ids(root, api_key),
    );
    let (body, from_user_endpoint) = payload_res?;
    let mut listed = parse_models(&body, live_catalog)?;
    let user_batch_ids = extract_batch_model_ids(&body).unwrap_or_default();
    let cache = if let Ok(mut guard) = target_cache.write() {
        guard.update_from_catalog(from_user_endpoint, user_batch_ids, live_catalog_batch_ids);
        guard.clone()
    } else {
        let mut fallback = BatchCache::default();
        fallback.update_from_catalog(from_user_endpoint, user_batch_ids, live_catalog_batch_ids);
        fallback
    };
    for model in &mut listed {
        let id = model
            .reference
            .strip_prefix(&format!("{PROVIDER_NAME}/"))
            .unwrap_or(&model.reference);
        if let Some(support) = cache.lookup(id) {
            model.batch_api = batch_api::openrouter_batch_capability(support);
        }
    }
    Ok((listed, cache))
}

pub(super) async fn models(base_url: Option<String>, live_catalog: &Catalog) -> Result<Vec<Model>> {
    let Some(api_key) = key(PROVIDER_NAME).await? else {
        return Ok(Vec::new());
    };
    let root = base_url
        .as_deref()
        .unwrap_or(DEFAULT_BASE_URL)
        .trim_end_matches('/');
    let (listed, _) = models_with_base(root, &api_key, live_catalog, batch_cache()).await?;
    Ok(listed)
}

pub(super) async fn inspect_model(
    id: &str,
    base_url: Option<String>,
    live_catalog: &Catalog,
) -> Result<Option<Model>> {
    let listed = models(base_url, live_catalog).await?;
    let exact = format!("{PROVIDER_NAME}/{id}");
    if let Some(model) = listed.iter().find(|model| model.reference == exact) {
        return Ok(Some(model.clone()));
    }
    if let Some(base) = id.strip_suffix(":batch") {
        let base_ref = format!("{PROVIDER_NAME}/{base}");
        if let Some(mut model) = listed.into_iter().find(|model| model.reference == base_ref) {
            model.reference = exact;
            return Ok(Some(model));
        }
    }
    Ok(None)
}

fn parse_models(body: &Value, live_catalog: &Catalog) -> Result<Vec<Model>> {
    let rows = body
        .get("data")
        .and_then(Value::as_array)
        .context("OpenRouter /models has no `data` array")?;
    let vendor = ProviderId::catalog(PROVIDER_NAME).context("rig knows no OpenRouter vendor")?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(model) = parse_row(row, vendor, live_catalog) else {
            continue;
        };
        out.push(model);
    }
    Ok(out)
}

fn parse_row(row: &Value, vendor: ProviderId, live_catalog: &Catalog) -> Option<Model> {
    let id = row.get("id")?.as_str()?.trim();
    if id.is_empty() || is_batch_only_row(row) {
        return None;
    }

    // Skip non-text output models (pure image/embedding/audio generators).
    if let Some(outputs) = row
        .pointer("/architecture/output_modalities")
        .and_then(Value::as_array)
    {
        let has_text = outputs.iter().any(|m| m.as_str() == Some("text"));
        let only_image = !outputs.is_empty() && outputs.iter().all(|m| m.as_str() == Some("image"));
        if !has_text || only_image {
            return None;
        }
    }

    let spec =
        catalog::lookup_spec(live_catalog, vendor, id).unwrap_or_else(|| unlisted(vendor, id));
    let mut model = Model::from(&spec);
    model.metadata_source = "live".to_owned();

    if let Some(name) = row
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        model.name = name.to_owned();
    }

    if let Some(ctx) = row
        .pointer("/top_provider/context_length")
        .and_then(Value::as_u64)
        .or_else(|| row.get("context_length").and_then(Value::as_u64))
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        model.context_window = Some(ctx);
    }

    if let Some(max_out) = row
        .pointer("/top_provider/max_completion_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        model.max_output_tokens = Some(max_out);
    }

    if let Some(inputs) = row
        .pointer("/architecture/input_modalities")
        .and_then(Value::as_array)
    {
        model.images = inputs.iter().any(|m| m.as_str() == Some("image"));
    }

    if let Some(prompt_price) = parse_price_per_million(row.pointer("/pricing/prompt")) {
        model.input_price = Some(prompt_price);
    }
    if let Some(completion_price) = parse_price_per_million(row.pointer("/pricing/completion")) {
        model.output_price = Some(completion_price);
    }

    let supported_params: Vec<&str> = row
        .get("supported_parameters")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    if !supported_params.is_empty() {
        model.tools = supported_params.contains(&"tools");
        let supports_structured = supported_params
            .iter()
            .any(|&p| p == "structured_outputs" || p == "response_format");
        if !model.tools && !supports_structured && !spec.tools && !spec.structured_output {
            return None;
        }
        model.sampling = parse_sampling(
            &supported_params,
            row.get("default_parameters"),
            &model.sampling,
        );
    }

    // Live reasoning metadata reported by OpenRouter (`reasoning.supported_efforts`,
    // `reasoning.mandatory`, `reasoning.default_effort`).
    if let Some(reasoning_obj) = row.get("reasoning").and_then(Value::as_object) {
        let mandatory = reasoning_obj
            .get("mandatory")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut raw_levels: Vec<String> = reasoning_obj
            .get("supported_efforts")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .collect()
            })
            .unwrap_or_default();
        if !raw_levels.is_empty() {
            if !mandatory {
                raw_levels.push("off".to_owned());
            }
            model.reasoning = true;
            model.reasoning_levels = canonical_reasoning_levels(&raw_levels);
            model.reasoning_source = "live".to_owned();
        }
        if let Some(default_effort) = reasoning_obj
            .get("default_effort")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
        {
            model.reasoning_default = Some(default_effort);
        }
    } else if !supported_params.is_empty() {
        let has_reasoning_param = supported_params
            .iter()
            .any(|&p| p == "reasoning" || p == "reasoning_effort" || p == "include_reasoning");
        if !has_reasoning_param {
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

fn parse_sampling(
    supported_params: &[&str],
    defaults: Option<&Value>,
    fallback: &ModelSampling,
) -> ModelSampling {
    let mut supported = Vec::new();
    let mut push = |key: &str| {
        if !supported.iter().any(|existing: &String| existing == key) {
            supported.push(key.to_owned());
        }
    };
    for &param in supported_params {
        match param {
            "temperature" => push("temperature"),
            "top_p" => push("top_p"),
            "top_k" => push("top_k"),
            "max_tokens" | "max_completion_tokens" => push("max_tokens"),
            "min_p" => push("min_p"),
            "repetition_penalty" | "repeat_penalty" => push("repeat_penalty"),
            "frequency_penalty" => push("frequency_penalty"),
            "presence_penalty" => push("presence_penalty"),
            _ => {}
        }
    }
    let has_sampling_controls = supported.iter().any(|k| k != "max_tokens");
    let mode = if has_sampling_controls {
        if fallback.mode == "reasoning_off" {
            "reasoning_off".to_owned()
        } else {
            "any".to_owned()
        }
    } else {
        "never".to_owned()
    };
    let defaults = defaults.and_then(Value::as_object);
    let get_f64 = |name: &str| {
        defaults
            .and_then(|obj| obj.get(name))
            .and_then(Value::as_f64)
    };
    let get_f32 = |name: &str| get_f64(name).map(|v| v as f32);
    let get_u32 = |name: &str| {
        defaults
            .and_then(|obj| obj.get(name))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
    };
    ModelSampling {
        mode,
        supported,
        max_temperature: fallback.max_temperature.or(Some(2.0)),
        default_temperature: get_f64("temperature").or(fallback.default_temperature),
        default_top_p: get_f64("top_p").or(fallback.default_top_p),
        default_top_k: get_u32("top_k").or(fallback.default_top_k),
        default_min_p: get_f32("min_p").or(fallback.default_min_p),
        default_repeat_penalty: get_f32("repetition_penalty")
            .or_else(|| get_f32("repeat_penalty"))
            .or(fallback.default_repeat_penalty),
        default_frequency_penalty: get_f32("frequency_penalty")
            .or(fallback.default_frequency_penalty),
        default_presence_penalty: get_f32("presence_penalty").or(fallback.default_presence_penalty),
    }
}

fn parse_price_per_million(value: Option<&Value>) -> Option<f64> {
    let raw = match value? {
        Value::String(s) => s.trim().parse::<f64>().ok()?,
        Value::Number(n) => n.as_f64()?,
        _ => return None,
    };
    if !raw.is_finite() || raw < 0.0 {
        return None;
    }
    Some((raw * 1_000_000.0 * 10_000.0).round() / 10_000.0)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_live_openrouter_reasoning_sampling_and_limits() {
        let payload = json!({
            "data": [{
                "id": "google/gemini-helium",
                "name": "Google: Gemini Helium",
                "context_length": 1048576,
                "architecture": {
                    "input_modalities": ["text", "image", "audio"],
                    "output_modalities": ["text"]
                },
                "pricing": {
                    "prompt": "0.0000015",
                    "completion": "0.0000075"
                },
                "top_provider": {
                    "context_length": 1048576,
                    "max_completion_tokens": 65536
                },
                "supported_parameters": [
                    "max_tokens", "reasoning", "reasoning_effort", "temperature", "tools", "top_p"
                ],
                "default_parameters": {
                    "temperature": 1.0,
                    "top_p": 0.95
                },
                "reasoning": {
                    "mandatory": true,
                    "supported_efforts": ["xhigh", "high", "medium", "low", "minimal"],
                    "default_effort": "medium"
                }
            }]
        });
        let models = parse_models(&payload, Catalog::builtin()).unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.reference, "openrouter/google/gemini-helium");
        assert_eq!(m.context_window, Some(1_048_576));
        assert_eq!(m.max_output_tokens, Some(65_536));
        assert!(m.images);
        assert!(m.tools);
        assert_eq!(
            m.reasoning_levels,
            vec!["minimal", "low", "medium", "high", "xhigh"]
        );
        assert_eq!(m.reasoning_default.as_deref(), Some("medium"));
        assert_eq!(m.reasoning_source, "live");
        assert_eq!(m.metadata_source, "live");
        assert_eq!(m.sampling.default_temperature, Some(1.0));
        assert_eq!(m.sampling.default_top_p, Some(0.95));
        assert!(m.sampling.supported.contains(&"temperature".to_owned()));
        assert!(!m.sampling.supported.contains(&"min_p".to_owned()));
        assert_eq!(m.input_price, Some(1.5));
        assert_eq!(m.output_price, Some(7.5));
    }

    #[test]
    fn extracts_only_true_batch_variants_and_skips_batch_only_rows() {
        let payload = json!({
            "data": [
                {
                    "id": "deepseek/deepseek-v4.1-flash",
                    "endpoints": ["/api/v1/chat/completions", "/api/v1/responses"],
                    "supported_parameters": ["tools", "structured_outputs"]
                },
                {
                    "id": "deepseek/deepseek-v4.1-flash:batch",
                    "endpoints": ["/api/v1/batches"],
                    "supported_parameters": ["tools", "structured_outputs"]
                },
                {
                    "id": "~deepseek/deepseek-flash-latest",
                    "endpoints": ["/api/v1/chat/completions"],
                    "supported_parameters": ["tools", "structured_outputs"]
                },
                {
                    "id": "openai/gpt-5",
                    "endpoints": ["/api/v1/chat/completions"],
                    "supported_parameters": ["tools", "structured_outputs"]
                },
                {
                    "id": "openai/gpt-5:batch",
                    "endpoints": ["/api/v1/batches"],
                    "supported_parameters": ["tools", "structured_outputs"]
                }
            ]
        });

        let batch_ids = extract_batch_model_ids(&payload).unwrap();
        assert!(batch_ids.contains("deepseek/deepseek-v4.1-flash"));
        assert!(batch_ids.contains("openai/gpt-5"));
        assert!(!batch_ids.contains("~deepseek/deepseek-flash-latest"));

        let listed = parse_models(&payload, Catalog::builtin()).unwrap();
        let refs: Vec<&str> = listed.iter().map(|m| m.reference.as_str()).collect();
        assert!(refs.contains(&"openrouter/deepseek/deepseek-v4.1-flash"));
        assert!(refs.contains(&"openrouter/~deepseek/deepseek-flash-latest"));
        assert!(refs.contains(&"openrouter/openai/gpt-5"));
        assert!(!refs.contains(&"openrouter/deepseek/deepseek-v4.1-flash:batch"));
        assert!(!refs.contains(&"openrouter/openai/gpt-5:batch"));
    }

    #[test]
    fn batch_cache_distinguishes_no_endpoint_vs_provider_restrictions_vs_runtime_reject() {
        let mut cache = BatchCache::default();
        let user_batch = HashSet::from(["openai/gpt-5".to_owned()]);
        let catalog_batch = HashSet::from([
            "openai/gpt-5".to_owned(),
            "deepseek/deepseek-v4.1-flash".to_owned(),
            "deepseek/deepseek-v4.1-flash-1017".to_owned(),
        ]);
        cache.update_from_catalog(true, user_batch, Some(catalog_batch));

        assert_eq!(cache.lookup("openai/gpt-5"), Some(BatchSupport::Supported));
        assert_eq!(
            cache.lookup("deepseek/deepseek-v4.1-flash"),
            Some(BatchSupport::Unsupported(
                REASON_ACCOUNT_PROVIDER_RESTRICTIONS.to_owned()
            ))
        );
        assert_eq!(
            cache.lookup("deepseek/deepseek-v4.1-flash-1017"),
            Some(BatchSupport::Unsupported(
                REASON_ACCOUNT_PROVIDER_RESTRICTIONS.to_owned()
            ))
        );
        assert_eq!(
            cache.lookup("~deepseek/deepseek-flash-latest"),
            Some(BatchSupport::Unsupported(
                REASON_NO_BATCH_ENDPOINT.to_owned()
            ))
        );

        // Runtime rejection overrides catalog eligibility with OpenRouter's exact message.
        cache.eligible.remove("openai/gpt-5");
        cache.runtime_rejected.insert(
            "openai/gpt-5".to_owned(),
            "Model 'openai/gpt-5' does not have an eligible :batch endpoint matching the account provider restrictions.".to_owned(),
        );
        assert_eq!(
            cache.lookup("openai/gpt-5"),
            Some(BatchSupport::Unsupported(
                "Model 'openai/gpt-5' does not have an eligible :batch endpoint matching the account provider restrictions.".to_owned()
            ))
        );
    }

    #[tokio::test]
    async fn models_with_base_uses_user_models_and_endpoints_filter() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("");
                    let body = match path {
                        "/models/user" => json!({
                            "data": [
                                {
                                    "id": "openai/gpt-5",
                                    "endpoints": ["/api/v1/chat/completions"],
                                    "supported_parameters": ["tools", "structured_outputs"]
                                },
                                {
                                    "id": "openai/gpt-5:batch",
                                    "endpoints": ["/api/v1/batches"],
                                    "supported_parameters": ["tools", "structured_outputs"]
                                },
                                {
                                    "id": "deepseek/deepseek-v4.1-flash",
                                    "endpoints": ["/api/v1/chat/completions"],
                                    "supported_parameters": ["tools", "structured_outputs"]
                                },
                                {
                                    "id": "deepseek/deepseek-v4.1-flash-1017",
                                    "endpoints": ["/api/v1/chat/completions"],
                                    "supported_parameters": ["tools", "structured_outputs"]
                                },
                                {
                                    "id": "~deepseek/deepseek-flash-latest",
                                    "endpoints": ["/api/v1/chat/completions"],
                                    "supported_parameters": ["tools", "structured_outputs"]
                                }
                            ]
                        })
                        .to_string(),
                        "/models?endpoints=%2Fapi%2Fv1%2Fbatches" => json!({
                            "data": [
                                {
                                    "id": "openai/gpt-5:batch",
                                    "endpoints": ["/api/v1/batches"]
                                },
                                {
                                    "id": "deepseek/deepseek-v4.1-flash:batch",
                                    "endpoints": ["/api/v1/batches"]
                                },
                                {
                                    "id": "deepseek/deepseek-v4.1-flash-1017:batch",
                                    "endpoints": ["/api/v1/batches"]
                                }
                            ]
                        })
                        .to_string(),
                        _ => json!({ "data": [] }).to_string(),
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let local_cache = RwLock::new(BatchCache::default());
        let (listed, _) = models_with_base(
            &format!("http://{addr}"),
            "sk-or-test",
            Catalog::builtin(),
            &local_cache,
        )
        .await
        .unwrap();

        let by_ref = |r: &str| {
            listed
                .iter()
                .find(|m| m.reference == r)
                .unwrap_or_else(|| panic!("missing {r}"))
        };
        assert_eq!(listed.len(), 4);
        assert!(by_ref("openrouter/openai/gpt-5").batch_api.supported);

        let flash = by_ref("openrouter/deepseek/deepseek-v4.1-flash");
        assert!(!flash.batch_api.supported);
        assert!(
            flash
                .batch_api
                .unavailable_reason
                .as_deref()
                .unwrap_or("")
                .contains("account provider restrictions")
        );

        let flash_1017 = by_ref("openrouter/deepseek/deepseek-v4.1-flash-1017");
        assert!(!flash_1017.batch_api.supported);
        assert!(
            flash_1017
                .batch_api
                .unavailable_reason
                .as_deref()
                .unwrap_or("")
                .contains("account provider restrictions")
        );

        let latest = by_ref("openrouter/~deepseek/deepseek-flash-latest");
        assert!(!latest.batch_api.supported);
        assert!(
            latest
                .batch_api
                .unavailable_reason
                .as_deref()
                .unwrap_or("")
                .contains("does not have an official :batch endpoint")
        );
    }
}

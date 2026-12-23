//! OpenRouter live model listing: reads `/api/v1/models` directly so newly
//! released models immediately report live context/output limits, reasoning
//! effort levels, supported sampling parameters, default sampling values,
//! modalities, and pricing.

use std::{
    collections::HashSet,
    sync::{OnceLock, RwLock},
    time::Duration,
};

use anyhow::{Context as _, Result, bail};
use rig_core::{
    catalog::Catalog,
    providers::{openrouter, registry::ProviderId},
};
use serde_json::Value;

use super::{batch_api, catalog, key, reqwest, unlisted};
use crate::{Model, ModelSampling, canonical_reasoning_levels};

pub(super) use openrouter::PROVIDER_NAME;

const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
const LIST_TIMEOUT: Duration = Duration::from_secs(12);
const BATCH_LIST_TIMEOUT: Duration = Duration::from_secs(6);

static BATCH_MODELS: OnceLock<RwLock<Option<HashSet<String>>>> = OnceLock::new();

fn batch_cache() -> &'static RwLock<Option<HashSet<String>>> {
    BATCH_MODELS.get_or_init(|| RwLock::new(None))
}

/// Returns whether OpenRouter's live `/models?variant=batch` listing confirmed
/// official Batch API support for `model_id`, or `None` if not yet fetched.
pub(super) fn cached_batch_support(model_id: &str) -> Option<bool> {
    let guard = batch_cache().read().ok()?;
    let set = guard.as_ref()?;
    let base = model_id
        .strip_suffix(":batch")
        .unwrap_or(model_id)
        .to_ascii_lowercase();
    Some(set.contains(&base))
}

async fn fetch_batch_model_ids(root: &str, api_key: &str) -> Option<HashSet<String>> {
    let url = format!("{root}/models?variant=batch");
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
    let rows = body.get("data").and_then(Value::as_array)?;
    let mut set = HashSet::with_capacity(rows.len());
    for row in rows {
        if let Some(id) = row.get("id").and_then(Value::as_str).map(str::trim)
            && !id.is_empty()
        {
            let base = id.strip_suffix(":batch").unwrap_or(id).to_ascii_lowercase();
            set.insert(base);
        }
    }
    Some(set)
}

pub(super) async fn models(base_url: Option<String>, live_catalog: &Catalog) -> Result<Vec<Model>> {
    let Some(api_key) = key(PROVIDER_NAME).await? else {
        return Ok(Vec::new());
    };
    let root = base_url
        .as_deref()
        .unwrap_or(DEFAULT_BASE_URL)
        .trim_end_matches('/');
    let url = format!("{root}/models");
    let (response_res, live_batch_ids) = tokio::join!(
        async {
            reqwest()?
                .get(&url)
                .bearer_auth(&api_key)
                .timeout(LIST_TIMEOUT)
                .send()
                .await
                .context("couldn't reach OpenRouter's /models endpoint")
        },
        fetch_batch_model_ids(root, &api_key),
    );
    let response = response_res?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        bail!("OpenRouter /models answered {status}: {body}");
    }
    let body: Value = response
        .json()
        .await
        .context("OpenRouter /models response was not valid JSON")?;
    let mut listed = parse_models(&body, live_catalog)?;
    if let Some(batch_ids) = live_batch_ids {
        if let Ok(mut guard) = batch_cache().write() {
            *guard = Some(batch_ids.clone());
        }
        for model in &mut listed {
            let id = model
                .reference
                .strip_prefix(&format!("{PROVIDER_NAME}/"))
                .unwrap_or(&model.reference);
            let base = id.strip_suffix(":batch").unwrap_or(id).to_ascii_lowercase();
            model.batch_api = batch_api::batch_api_capability_static(
                PROVIDER_NAME,
                id,
                None,
                Some(batch_ids.contains(&base)),
            );
        }
    }
    Ok(listed)
}

pub(super) async fn inspect_model(
    id: &str,
    base_url: Option<String>,
    live_catalog: &Catalog,
) -> Result<Option<Model>> {
    let listed = models(base_url, live_catalog).await?;
    Ok(listed
        .into_iter()
        .find(|model| model.reference == format!("{PROVIDER_NAME}/{id}")))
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
    if id.is_empty() {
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
}

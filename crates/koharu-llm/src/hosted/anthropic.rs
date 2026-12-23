//! Anthropic live model listing & capability inspection (`/v1/models` and
//! `/v1/models/{id}`): captures live `max_input_tokens`, `max_tokens`,
//! `capabilities.thinking`, `capabilities.effort`, and `capabilities.image_input`
//! alongside the live `models.dev` catalog overlay.

use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use rig_core::{
    catalog::Catalog,
    providers::{anthropic, registry::ProviderId},
};
use serde_json::Value;

use super::{catalog, key, reqwest, unlisted};
use crate::{Model, canonical_reasoning_levels};

pub(super) use anthropic::PROVIDER_NAME;

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";
const LIST_TIMEOUT: Duration = Duration::from_secs(12);
const MAX_PAGES: usize = 10;

fn models_url(base_url: Option<&str>) -> String {
    let root = base_url.unwrap_or(DEFAULT_BASE_URL).trim_end_matches('/');
    if root.ends_with("/v1") {
        format!("{root}/models")
    } else {
        format!("{root}/v1/models")
    }
}

pub(super) async fn models(base_url: Option<String>, live_catalog: &Catalog) -> Result<Vec<Model>> {
    let Some(api_key) = key(PROVIDER_NAME).await? else {
        return Ok(Vec::new());
    };
    let vendor = ProviderId::catalog(PROVIDER_NAME).context("rig knows no Anthropic vendor")?;
    let base = models_url(base_url.as_deref());
    let client = reqwest()?;
    let mut after_id: Option<String> = None;
    let mut out = Vec::new();

    for _ in 0..MAX_PAGES {
        let mut url = url::Url::parse(&base)?;
        {
            let mut query = url.query_pairs_mut();
            query.append_pair("limit", "100");
            if let Some(cursor) = after_id.as_deref() {
                query.append_pair("after_id", cursor);
            }
        }
        let response = client
            .get(url.as_str())
            .header("x-api-key", &api_key)
            .header("anthropic-version", API_VERSION)
            .timeout(LIST_TIMEOUT)
            .send()
            .await
            .context("couldn't reach Anthropic's /v1/models endpoint")?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            bail!("Anthropic /v1/models answered {status}: {body}");
        }
        let page: Value = response
            .json()
            .await
            .context("Anthropic /v1/models response was not valid JSON")?;
        if let Some(entries) = page.get("data").and_then(Value::as_array) {
            for entry in entries {
                if let Some(model) = parse_model_entry(entry, vendor, live_catalog) {
                    out.push(model);
                }
            }
        }
        let has_more = page
            .get("has_more")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let next_cursor = page
            .get("last_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
        if !has_more || next_cursor.is_none() || next_cursor == after_id {
            break;
        }
        after_id = next_cursor;
    }

    Ok(out)
}

pub(super) async fn inspect_model(
    id: &str,
    base_url: Option<String>,
    live_catalog: &Catalog,
) -> Result<Option<Model>> {
    let Some(api_key) = key(PROVIDER_NAME).await? else {
        return Ok(None);
    };
    let vendor = ProviderId::catalog(PROVIDER_NAME).context("rig knows no Anthropic vendor")?;
    let url = format!("{}/{id}", models_url(base_url.as_deref()));
    let response = reqwest()?
        .get(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", API_VERSION)
        .timeout(LIST_TIMEOUT)
        .send()
        .await?;
    if !response.status().is_success() {
        return Ok(None);
    }
    let entry: Value = response.json().await?;
    Ok(parse_model_entry(&entry, vendor, live_catalog))
}

fn parse_model_entry(entry: &Value, vendor: ProviderId, live_catalog: &Catalog) -> Option<Model> {
    let id = entry.get("id")?.as_str()?.trim();
    if id.is_empty() {
        return None;
    }
    let spec =
        catalog::lookup_spec(live_catalog, vendor, id).unwrap_or_else(|| unlisted(vendor, id));
    let mut model = Model::from(&spec);
    model.metadata_source = "live".to_owned();

    if let Some(name) = entry
        .get("display_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        model.name = name.to_owned();
    }
    if let Some(max_input) = entry
        .get("max_input_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        model.context_window = Some(max_input);
    }
    if let Some(max_output) = entry
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        model.max_output_tokens = Some(max_output);
    }

    if let Some(caps) = entry.get("capabilities").and_then(Value::as_object) {
        if let Some(img) = caps
            .get("image_input")
            .and_then(|v| v.get("supported"))
            .and_then(Value::as_bool)
        {
            model.images = img;
        }
        let thinking_supported = caps
            .get("thinking")
            .and_then(|v| v.get("supported"))
            .and_then(Value::as_bool);
        let can_disable = entry
            .pointer("/capabilities/thinking/types/disabled/supported")
            .and_then(Value::as_bool);
        let effort_obj = caps.get("effort").and_then(Value::as_object);
        let effort_supported = effort_obj
            .and_then(|e| e.get("supported"))
            .and_then(Value::as_bool);

        if thinking_supported == Some(false) {
            model.reasoning = false;
            model.reasoning_levels.clear();
            model.reasoning_default = None;
            model.reasoning_source = "live".to_owned();
        } else if let Some(effort_obj) = effort_obj
            && effort_supported == Some(true)
        {
            let mut levels = Vec::new();
            if can_disable == Some(true) {
                levels.push("off".to_owned());
            }
            for level in ["low", "medium", "high", "xhigh", "max"] {
                if effort_obj
                    .get(level)
                    .and_then(|v| v.get("supported"))
                    .and_then(Value::as_bool)
                    == Some(true)
                {
                    levels.push(level.to_owned());
                }
            }
            if !levels.is_empty() {
                model.reasoning = true;
                model.reasoning_levels = canonical_reasoning_levels(&levels);
                model.reasoning_source = "live".to_owned();
            }
        } else if can_disable == Some(false) && !model.reasoning_levels.is_empty() {
            model.reasoning_levels.retain(|l| l != "off");
            model.reasoning_source = "live".to_owned();
        }
    }

    Some(model)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_live_anthropic_model_capabilities() {
        let vendor = ProviderId::catalog(PROVIDER_NAME).unwrap();
        let entry = json!({
            "id": "claude-sonnet-4-6",
            "display_name": "Claude Sonnet 4.6",
            "max_input_tokens": 1000000,
            "max_tokens": 128000,
            "capabilities": {
                "image_input": { "supported": true },
                "thinking": {
                    "supported": true,
                    "types": { "disabled": { "supported": true } }
                },
                "effort": {
                    "supported": true,
                    "low": { "supported": true },
                    "medium": { "supported": true },
                    "high": { "supported": true },
                    "max": { "supported": true }
                }
            }
        });
        let model = parse_model_entry(&entry, vendor, Catalog::builtin()).unwrap();
        assert_eq!(model.context_window, Some(1_000_000));
        assert_eq!(model.max_output_tokens, Some(128_000));
        assert!(model.images);
        assert_eq!(
            model.reasoning_levels,
            vec!["off", "low", "medium", "high", "max"]
        );
        assert_eq!(model.reasoning_source, "live");
        assert_eq!(model.metadata_source, "live");
    }
}

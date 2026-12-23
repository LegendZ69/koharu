//! Live `models.dev` catalog overlay on top of rig's built-in catalog.
//!
//! Fetches `https://models.dev/api.json` with an in-memory TTL and an on-disk
//! cache under `~/.koharu/cache/models-dev.json`, overlaying newly released
//! models (such as `gemini-helium`), updated token limits, reasoning levels,
//! sampling flags, and prices onto [`Catalog::builtin`] via
//! [`Catalog::with_models_dev`]. Falls back cleanly to the cached or built-in
//! catalog when offline.

use std::{
    path::PathBuf,
    sync::{OnceLock, RwLock},
    time::{Duration, Instant, SystemTime},
};

use rig_core::{
    catalog::{Catalog, ModelSpec},
    providers::{anthropic, gemini, registry::ProviderId},
};
use tokio::sync::Mutex;

use super::{reqwest, vertex};

const MODELS_DEV_URL: &str = "https://models.dev/api.json";
const REFRESH_TTL: Duration = Duration::from_secs(10 * 60);
const FETCH_TIMEOUT: Duration = Duration::from_secs(15);

struct State {
    catalog: Catalog,
    last_refresh: Option<Instant>,
    etag: Option<String>,
}

static STATE: OnceLock<RwLock<State>> = OnceLock::new();
static FETCH_LOCK: Mutex<()> = Mutex::const_new(());

fn cache_path() -> Option<PathBuf> {
    dirs::home_dir().map(|home| home.join(".koharu").join("cache").join("models-dev.json"))
}

fn load_initial() -> Catalog {
    let builtin = Catalog::builtin().clone();
    let Some(path) = cache_path() else {
        return builtin;
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return builtin;
    };
    let newer_than_builtin = meta
        .modified()
        .ok()
        .is_none_or(|modified| modified >= Catalog::generated_at());
    if !newer_than_builtin {
        return builtin;
    }
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return builtin;
    };
    match Catalog::from_models_dev(&raw) {
        Ok((fetched, _skipped)) => builtin.with_models_dev(&fetched),
        Err(error) => {
            tracing::debug!("ignoring unreadable cached models-dev.json: {error}");
            builtin
        }
    }
}

fn state() -> &'static RwLock<State> {
    STATE.get_or_init(|| {
        RwLock::new(State {
            catalog: load_initial(),
            last_refresh: None,
            etag: None,
        })
    })
}

/// Returns the latest in-memory catalog (built-in overlaid with the newest
/// fetched `models.dev` snapshot, without blocking on the network).
#[must_use]
pub(crate) fn current() -> Catalog {
    state()
        .read()
        .map(|guard| guard.catalog.clone())
        .unwrap_or_else(|_| Catalog::builtin().clone())
}

/// Refreshes the live `models.dev` catalog overlay when stale or when `force`
/// is true. Never fails the caller: on timeout or network error, returns the
/// latest cached/built-in catalog.
pub(crate) async fn refresh(force: bool) -> Catalog {
    if !force
        && let Ok(guard) = state().read()
        && guard
            .last_refresh
            .is_some_and(|at| at.elapsed() < REFRESH_TTL)
    {
        return guard.catalog.clone();
    }

    let _lock = FETCH_LOCK.lock().await;
    let etag = {
        let Ok(guard) = state().read() else {
            return Catalog::builtin().clone();
        };
        if !force
            && guard
                .last_refresh
                .is_some_and(|at| at.elapsed() < REFRESH_TTL)
        {
            return guard.catalog.clone();
        }
        guard.etag.clone()
    };

    match fetch_models_dev(etag.as_deref()).await {
        Ok(FetchOutcome::NotModified) => {
            if let Ok(mut guard) = state().write() {
                guard.last_refresh = Some(Instant::now());
                return guard.catalog.clone();
            }
        }
        Ok(FetchOutcome::Updated { raw, etag }) => {
            let parsed = tokio::task::spawn_blocking(move || {
                let result = Catalog::from_models_dev(&raw).map(|(fetched, skipped)| {
                    let merged = Catalog::builtin().with_models_dev(&fetched);
                    (merged, skipped.len())
                });
                (result, raw)
            })
            .await;
            match parsed {
                Ok((Ok((merged, skipped_count)), raw)) => {
                    tracing::debug!(
                        skipped = skipped_count,
                        "refreshed live models.dev catalog overlay"
                    );
                    if let Some(path) = cache_path() {
                        let _ = write_cache(&path, &raw);
                    }
                    if let Ok(mut guard) = state().write() {
                        guard.catalog = merged.clone();
                        guard.last_refresh = Some(Instant::now());
                        guard.etag = etag;
                    }
                    return merged;
                }
                Ok((Err(error), _)) => {
                    tracing::warn!("failed to parse live models.dev catalog: {error}");
                }
                Err(error) => {
                    tracing::warn!("live models.dev catalog task failed: {error}");
                }
            }
        }
        Err(error) => {
            tracing::debug!("couldn't refresh live models.dev catalog: {error:#}");
        }
    }

    // Back off briefly even after an error so repeated non-forced reads don't
    // stall every call when offline.
    if !force
        && let Ok(mut guard) = state().write()
        && guard.last_refresh.is_none()
    {
        guard.last_refresh = Some(Instant::now());
    }
    current()
}

enum FetchOutcome {
    NotModified,
    Updated { raw: String, etag: Option<String> },
}

async fn fetch_models_dev(etag: Option<&str>) -> anyhow::Result<FetchOutcome> {
    let client = reqwest()?;
    let mut request = client.get(MODELS_DEV_URL).timeout(FETCH_TIMEOUT);
    if let Some(etag) = etag {
        request = request.header(http::header::IF_NONE_MATCH, etag);
    }
    let response = request.send().await?;
    if response.status() == http::StatusCode::NOT_MODIFIED {
        return Ok(FetchOutcome::NotModified);
    }
    let response = response.error_for_status()?;
    let next_etag = response
        .headers()
        .get(http::header::ETAG)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let raw = response.text().await?;
    Ok(FetchOutcome::Updated {
        raw,
        etag: next_etag,
    })
}

fn write_cache(path: &PathBuf, raw: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs_err::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "json.tmp.{}",
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    fs_err::write(&tmp, raw)?;
    fs_err::rename(&tmp, path)?;
    Ok(())
}

/// Resolves a model spec from `catalog` under `vendor` and `id`, with
/// cross-catalog fallbacks for Vertex AI Gemini (`gcp.gemini`) and Vertex AI
/// Claude (`anthropic`) so newly released models immediately inherit full
/// limits, reasoning levels, modalities, and pricing even before `google-vertex`
/// mirrors them.
pub(crate) fn lookup_spec(catalog: &Catalog, vendor: ProviderId, id: &str) -> Option<ModelSpec> {
    if let Some(found) = catalog.get(vendor, id) {
        let mut spec = found.spec.clone();
        spec.id = id.to_owned();
        return Some(spec);
    }
    if vendor.vendor() == vertex::PROVIDER_NAME {
        if id.starts_with("gemini-")
            && let Some(gemini_vendor) = ProviderId::catalog(gemini::PROVIDER_NAME)
            && let Some(found) = catalog.get(gemini_vendor, id)
        {
            let mut spec = found.spec.clone();
            spec.provider = vendor;
            spec.id = id.to_owned();
            return Some(spec);
        }
        if id.starts_with("claude-") {
            let lookup_id = id.strip_suffix("@default").unwrap_or(id).replace('@', "-");
            if let Some(anth_vendor) = ProviderId::catalog(anthropic::PROVIDER_NAME)
                && let Some(found) = catalog.get(anth_vendor, &lookup_id)
            {
                let mut spec = found.spec.clone();
                spec.provider = vendor;
                spec.id = id.to_owned();
                return Some(spec);
            }
        }
    }
    if vendor.vendor() == gemini::PROVIDER_NAME
        && let Some(vertex_vendor) = ProviderId::catalog(vertex::PROVIDER_NAME)
        && let Some(found) = catalog.get(vertex_vendor, id)
    {
        let mut spec = found.spec.clone();
        spec.provider = vendor;
        spec.id = id.to_owned();
        return Some(spec);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_exposes_new_google_model_under_vertexai_via_lookup_spec() {
        let raw = r#"{
            "google": {
                "models": {
                    "gemini-helium": {
                        "id": "gemini-helium",
                        "name": "Gemini Helium",
                        "reasoning": true,
                        "reasoning_options": [
                            {"type": "effort", "values": ["minimal", "low", "medium", "high", "xhigh"]}
                        ],
                        "tool_call": true,
                        "structured_output": true,
                        "temperature": true,
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 1048576, "output": 65536},
                        "cost": {"input": 1.5, "output": 7.5}
                    }
                }
            }
        }"#;
        let (fetched, _) = Catalog::from_models_dev(raw).expect("valid models.dev json");
        let merged = Catalog::builtin().with_models_dev(&fetched);
        let vertex = ProviderId::catalog(vertex::PROVIDER_NAME).unwrap();
        let spec = lookup_spec(&merged, vertex, "gemini-helium").expect("gemini-helium on vertex");
        assert_eq!(spec.provider.vendor(), vertex::PROVIDER_NAME);
        assert_eq!(spec.id, "gemini-helium");
        assert_eq!(spec.display_name, "Gemini Helium");
        assert_eq!(spec.context_window, Some(1_048_576));
        assert_eq!(spec.max_output_tokens, Some(65_536));
        assert!(spec.input.image);
        assert!(spec.tools);
        assert!(spec.reasoning.supported());
        let levels = spec.reasoning.levels().expect("listed levels");
        assert_eq!(levels.len(), 5);
    }

    #[tokio::test]
    #[ignore = "live network check against models.dev/api.json"]
    async fn live_models_dev_overlay_surfaces_gemini_helium_under_vertexai() {
        let merged = refresh(true).await;
        let vertex = ProviderId::catalog(vertex::PROVIDER_NAME).unwrap();
        let spec = lookup_spec(&merged, vertex, "gemini-helium")
            .expect("live models.dev overlay should expose gemini-helium under vertexai");
        assert_eq!(spec.context_window, Some(1_048_576));
        assert_eq!(spec.max_output_tokens, Some(65_536));
        let model = crate::Model::from(&spec);
        assert_eq!(model.reference, "vertexai/gemini-helium");
        assert_eq!(
            model.reasoning_levels,
            vec!["minimal", "low", "medium", "high", "xhigh"]
        );
        assert_eq!(model.sampling.mode, "never");
        assert!(!model.safety_filters.is_empty());
    }
}

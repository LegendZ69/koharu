//! ChatGPT sign-in through rig's ChatGPT provider, the route Codex uses,
//! with rig's record kept in Koharu's encrypted secrets.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use futures::future::BoxFuture;
use http::{HeaderValue, header::AUTHORIZATION, request::Parts};
use koharu_config::secrets;
use rig_core::{
    catalog::{Catalog, ModelSpec, ReasoningSupport},
    providers::auth::{DeviceCodeHandler, DeviceCodePrompt},
    providers::chatgpt::auth::{self, AuthSource, Authenticator, SignInMethod},
    providers::registry::ProviderId,
};
use rig_reqwest::ReqwestClient;
use serde_json::Value;

use super::{Http, Secrets, SignIn, SignInPrompt, catalog};
use crate::{Model, canonical_reasoning_levels};

pub(super) use rig_core::providers::chatgpt::PROVIDER_NAME;

fn authenticator(device_code: DeviceCodeHandler) -> Authenticator {
    Authenticator::new(AuthSource::OAuth, Secrets, device_code, true).with_app_name("Koharu")
}

/// Signs in with the user's ChatGPT plan in the system browser, or with a
/// device code when the browser's sign-in can't listen for its answer.
/// `prompt` hears what the user must do.
pub(super) async fn sign_in(prompt: impl Fn(SignInPrompt) + Send + Sync + 'static) -> Result<()> {
    let prompt = Arc::new(prompt);
    let device_code = Arc::clone(&prompt);
    authenticator(DeviceCodeHandler::new(move |code: DeviceCodePrompt| {
        device_code(SignInPrompt {
            url: code.verification_uri,
            opened: false,
            code: Some(code.user_code),
        });
    }))
    .sign_in(&Http::auth(), SignInMethod::Browser, |asked| match asked {
        auth::SignInPrompt::Browser(page) => prompt(SignInPrompt {
            url: page.authorize_url,
            opened: page.browser_launched,
            code: None,
        }),
        auth::SignInPrompt::BrowserUnavailable(reason) => {
            tracing::info!(
                "ChatGPT's browser sign-in can't listen, so a device code follows: {reason}"
            );
        }
    })
    .await?;
    Ok(())
}

/// Signs out: ChatGPT revokes the tokens, and the record is deleted.
pub(super) async fn sign_out() -> Result<()> {
    authenticator(DeviceCodeHandler::default())
        .sign_out(&Http::auth())
        .await?;
    Ok(())
}

/// The signed-in plan's credential and account, on each request.
struct Plan(Authenticator);

impl SignIn for Plan {
    fn authorize<'a>(&'a self, parts: &'a mut Parts) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let credential = self.0.auth_context(&ReqwestClient::default()).await?;
            let bearer = format!("Bearer {}", credential.api_key.expose());
            parts
                .headers
                .insert(AUTHORIZATION, HeaderValue::try_from(bearer)?);
            if let Some(account) = credential.account_id {
                parts
                    .headers
                    .insert("chatgpt-account-id", HeaderValue::try_from(account)?);
            }
            Ok(())
        })
    }
}

/// The HTTP client for the signed-in plan's models, or none while nobody is
/// signed in.
pub(super) async fn http() -> Result<Option<Http>> {
    Ok(secrets::get(PROVIDER_NAME)
        .await?
        .map(|_| Http::signed_in(Plan(authenticator(DeviceCodeHandler::default())))))
}

/// Codex's model list for the signed-in plan, or none when nobody signed in,
/// combining live Codex model capabilities (context window, supported reasoning
/// levels, default reasoning level) with the live `models.dev` catalog overlay.
pub(super) async fn models(client: &reqwest::Client, live_catalog: &Catalog) -> Result<Vec<Model>> {
    if secrets::get(PROVIDER_NAME).await?.is_none() {
        return Ok(Vec::new());
    }
    let context = authenticator(DeviceCodeHandler::default())
        .auth_context(&Http::auth())
        .await?;
    // Codex sends its own release as `client_version`, which the list requires,
    // and the list offers only the models that release can drive, so this
    // follows Codex's current release.
    let mut request = client
        .get("https://chatgpt.com/backend-api/codex/models?client_version=0.177.1")
        .bearer_auth(context.api_key.expose());
    if let Some(account) = &context.account_id {
        request = request.header("chatgpt-account-id", account);
    }
    let response = request.send().await?;
    let status = response.status();
    if !status.is_success() {
        bail!("Codex's model list answered {status}");
    }
    let body: Value = response.json().await?;
    let models = body
        .get("models")
        .and_then(Value::as_array)
        .context("Codex's model list has no `models` array")?;
    let vendor = ProviderId::catalog(PROVIDER_NAME).context("rig knows no ChatGPT vendor")?;
    Ok(models
        .iter()
        .filter(|model| {
            let listed = model
                .get("visibility")
                .and_then(Value::as_str)
                .is_none_or(|visibility| visibility.eq_ignore_ascii_case("list"));
            listed && model.get("show_in_picker").and_then(Value::as_bool) != Some(false)
        })
        .filter_map(|row| {
            let id = row.get("slug")?.as_str()?;
            let spec = catalog::lookup_spec(live_catalog, vendor, id).unwrap_or_else(|| {
                let mut spec = ModelSpec::new(vendor, id)
                    .with_tools(true)
                    .with_reasoning(ReasoningSupport::Unknown { default: None });
                spec.input.image = true;
                spec
            });
            let mut model = Model::from(&spec);
            model.metadata_source = "live".to_owned();
            if let Some(name) = row
                .get("display_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|n| !n.is_empty())
            {
                model.name = name.to_owned();
            }
            if let Some(ctx) = row
                .get("context_window")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
            {
                model.context_window = Some(ctx);
            }
            if let Some(max_out) = row
                .get("max_output_tokens")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
            {
                model.max_output_tokens = Some(max_out);
            }
            if let Some(levels) = row
                .get("supported_reasoning_levels")
                .and_then(Value::as_array)
            {
                let parsed: Vec<String> = levels
                    .iter()
                    .filter_map(|entry| {
                        entry
                            .as_str()
                            .or_else(|| entry.get("effort").and_then(Value::as_str))
                            .map(|s| s.trim().to_ascii_lowercase())
                            .filter(|s| !s.is_empty())
                    })
                    .collect();
                if !parsed.is_empty() {
                    model.reasoning = true;
                    model.reasoning_levels = canonical_reasoning_levels(&parsed);
                    model.reasoning_source = "live".to_owned();
                } else {
                    model.reasoning = false;
                    model.reasoning_levels.clear();
                    model.reasoning_default = None;
                    model.reasoning_source = "live".to_owned();
                }
            }
            if let Some(default_level) = row
                .get("default_reasoning_level")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
            {
                model.reasoning_default = Some(default_level);
            }
            Some(model)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The credential is read at each request, in place of the empty key the
    /// model was connected with.
    #[tokio::test]
    async fn a_signed_in_request_carries_the_current_credential() {
        let plan = Plan(Authenticator::new(
            AuthSource::AccessToken {
                access_token: "token".to_owned(),
                account_id: Some("account".to_owned()),
            },
            Secrets,
            DeviceCodeHandler::default(),
            true,
        ));
        let (mut parts, ()) = http::Request::post("https://chatgpt.com")
            .header(AUTHORIZATION, "Bearer ")
            .body(())
            .unwrap()
            .into_parts();
        plan.authorize(&mut parts).await.unwrap();
        assert_eq!(parts.headers[AUTHORIZATION], "Bearer token");
        assert_eq!(parts.headers["chatgpt-account-id"], "account");
    }
}

//! How each vendor's models keep to a JSON schema, which rig's catalog
//! doesn't say.

use rig_agent::agent::{
    AgentBuilder, AgentHook, HookContext, ModelTurnAction, ModelTurnFinished, OutcomeAction,
    OutcomeEvent, OutputMode,
};
use rig_core::{
    completion::{AssistantContent, FinishReason},
    driver::DynModel,
    effect::Answered,
    error::{ErrorKind, ErrorReport},
    operation::Completion,
    providers::{
        anthropic, chatgpt, copilot, deepseek, gemini, huggingface, minimax, moonshot, openrouter,
        together,
    },
    structured_output::json_in_text,
};
use serde::{Deserialize, Serialize, de::IgnoredAny};
use serde_json::{Map, Value, json};

use crate::{
    KOHARU,
    batch_policy::{is_gemini_4, is_gemini_36_plus},
    hosted::{openai_compatible, vertex},
};

/// Optional generation / sampling parameters for translation requests.
/// Unset (`None`) fields leave the model or provider's default untouched.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, specta::Type)]
#[serde(default)]
pub struct GenerationSettings {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    /// Maximum output tokens per page (scaled by page count in multi-page batches).
    pub max_tokens: Option<u32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
}

/// Adjustable provider safety filter level (for Gemini and Vertex AI Gemini).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, specta::Type)]
#[serde(rename_all = "snake_case")]
pub enum SafetyFilter {
    #[default]
    Default,
    Off,
    BlockOnlyHigh,
    BlockMediumAndAbove,
    BlockLowAndAbove,
}

impl SafetyFilter {
    fn gemini_threshold(self) -> Option<&'static str> {
        match self {
            Self::Default => None,
            Self::Off => Some("BLOCK_NONE"),
            Self::BlockOnlyHigh => Some("BLOCK_ONLY_HIGH"),
            Self::BlockMediumAndAbove => Some("BLOCK_MEDIUM_AND_ABOVE"),
            Self::BlockLowAndAbove => Some("BLOCK_LOW_AND_ABOVE"),
        }
    }
}

/// rig's agent builder on `model`, asking for answers `schema` describes in
/// the way its vendor keeps to one. An answer that doesn't fit it is asked for
/// once more, and fails the run if that one doesn't either.
#[must_use]
pub fn answers(model: &DynModel<Completion>, schema: schemars::Schema) -> AgentBuilder {
    answers_with(
        model,
        schema,
        &GenerationSettings::default(),
        SafetyFilter::Default,
        1,
        None,
    )
}

/// Maximum top-level object properties to send in Gemini's native
/// `responseJsonSchema`. Large multi-page translation batches can carry
/// hundreds of keys (`p001_01`..), which exceeds Gemini's constrained-decoding
/// state limit (`INVALID_ARGUMENT: too many states for serving`).
pub const GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES: usize = 64;

fn schema_property_count(schema: &schemars::Schema) -> usize {
    schema
        .as_value()
        .get("properties")
        .and_then(Value::as_object)
        .map_or(0, Map::len)
}

/// Like [`answers`], applying user-configured sampling parameters, safety filter
/// settings, batch page count (for scaling `max_tokens`), and optional extra
/// provider parameters without clobbering vendor defaults.
#[must_use]
pub fn answers_with(
    model: &DynModel<Completion>,
    schema: schemars::Schema,
    generation: &GenerationSettings,
    safety: SafetyFilter,
    pages: usize,
    extra: Option<Map<String, Value>>,
) -> AgentBuilder {
    let spec = model.spec();
    let vendor = spec.map_or("", |spec| spec.provider.vendor());
    let model_id = spec.map_or("", |spec| spec.id.as_str());
    let is_gemini_wire = vendor == gemini::PROVIDER_NAME
        || (vendor == vertex::PROVIDER_NAME && model_id.starts_with("gemini-"));
    // Per official Gemini/Vertex AI docs, Gemini 3.6+ and Gemini 4 models
    // ignore custom `temperature`, `topP`, and `topK` values and emit
    // deprecation warnings (and will return 400 errors in a future release).
    let gemini_sampling_supported =
        is_gemini_wire && !is_gemini_4(model_id) && !is_gemini_36_plus(model_id);
    let catalog_forbids_sampling =
        spec.is_some_and(|s| matches!(s.sampling, Some(rig_core::catalog::Sampling::Never)));
    let property_count = schema_property_count(&schema);
    let mode = if is_gemini_wire && property_count > GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES {
        OutputMode::Prompted
    } else {
        output_mode(vendor, model_id)
    };
    let gemini_json_mode = is_gemini_wire && matches!(mode, OutputMode::Prompted);
    let mut builder = AgentBuilder::new(model.clone())
        .output_schema_raw(schema)
        .output_mode(mode)
        .default_max_turns(2)
        .add_hook(Whole);

    if let Some(temperature) = generation.temperature
        && !catalog_forbids_sampling
        && (!is_gemini_wire || gemini_sampling_supported)
    {
        builder = builder.temperature(temperature);
    }
    if let Some(per_page) = generation.max_tokens.filter(|&n| n > 0) {
        let scaled = u64::from(per_page).saturating_mul(pages.max(1) as u64);
        let cap = spec
            .and_then(|s| s.output_limit().or(s.max_output_tokens))
            .map(u64::from)
            .unwrap_or(65_536);
        builder = builder.max_tokens(scaled.min(cap).max(1));
    }

    let mut merged = Map::new();
    if let Some(Value::Object(base)) = params(vendor) {
        merged.extend(base);
    }

    if is_gemini_wire {
        let mut gen_cfg = Map::new();
        if gemini_json_mode {
            // Keep JSON-mode enforcement without sending an oversized schema FSM.
            gen_cfg.insert("responseMimeType".to_owned(), json!("application/json"));
        }
        if gemini_sampling_supported && !catalog_forbids_sampling {
            if let Some(top_p) = generation.top_p {
                gen_cfg.insert("topP".to_owned(), json!(top_p));
            }
            if let Some(top_k) = generation.top_k {
                gen_cfg.insert("topK".to_owned(), json!(top_k));
            }
        }
        if !gen_cfg.is_empty() {
            merged.insert("generationConfig".to_owned(), Value::Object(gen_cfg));
        }
        if let Some(threshold) = safety.gemini_threshold() {
            merged.insert(
                "safetySettings".to_owned(),
                json!([
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": threshold},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": threshold},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": threshold},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": threshold},
                ]),
            );
        }
    } else if vendor == KOHARU {
        if let Some(top_p) = generation.top_p {
            merged.insert("top_p".to_owned(), json!(top_p));
        }
        if let Some(top_k) = generation.top_k {
            merged.insert("top_k".to_owned(), json!(top_k));
        }
        if let Some(min_p) = generation.min_p {
            merged.insert("min_p".to_owned(), json!(min_p));
        }
        if let Some(repeat_penalty) = generation.repeat_penalty {
            merged.insert("repeat_penalty".to_owned(), json!(repeat_penalty));
        }
        if let Some(frequency_penalty) = generation.frequency_penalty {
            merged.insert("frequency_penalty".to_owned(), json!(frequency_penalty));
        }
        if let Some(presence_penalty) = generation.presence_penalty {
            merged.insert("presence_penalty".to_owned(), json!(presence_penalty));
        }
    } else if vendor == anthropic::PROVIDER_NAME
        || (vendor == vertex::PROVIDER_NAME && model_id.starts_with("claude-"))
    {
        if let Some(top_p) = generation.top_p {
            merged.insert("top_p".to_owned(), json!(top_p));
        }
        if let Some(top_k) = generation.top_k {
            merged.insert("top_k".to_owned(), json!(top_k));
        }
    } else {
        // OpenAI-compatible and gateway providers.
        if let Some(top_p) = generation.top_p {
            merged.insert("top_p".to_owned(), json!(top_p));
        }
        if let Some(frequency_penalty) = generation.frequency_penalty {
            merged.insert("frequency_penalty".to_owned(), json!(frequency_penalty));
        }
        if let Some(presence_penalty) = generation.presence_penalty {
            merged.insert("presence_penalty".to_owned(), json!(presence_penalty));
        }
        if matches!(
            vendor,
            openrouter::PROVIDER_NAME | "ollama" | "lmstudio" | "openai-compatible"
        ) {
            if let Some(top_k) = generation.top_k {
                merged.insert("top_k".to_owned(), json!(top_k));
            }
            if let Some(min_p) = generation.min_p {
                merged.insert("min_p".to_owned(), json!(min_p));
            }
            if let Some(repeat_penalty) = generation.repeat_penalty {
                merged.insert("repetition_penalty".to_owned(), json!(repeat_penalty));
            }
        }
    }

    if let Some(extra) = extra {
        merged.extend(extra);
    }

    if !merged.is_empty() {
        builder = builder.additional_params(Value::Object(merged));
    }
    builder
}

/// Stops a run at an answer its provider filtered, or its token limit cut off:
/// asked for again, the cut one would have less room, as it goes with the
/// request.
struct Whole;

impl AgentHook for Whole {
    /// A filtered answer is refused, as a blocked request is.
    async fn on_outcome(&self, _ctx: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        match event.outcome {
            Ok(Answered::Completion(answer))
                if answer.finish_reason() == Some(FinishReason::ContentFilter) =>
            {
                OutcomeAction::replace(Err(ErrorReport {
                    refusal: true,
                    ..ErrorReport::new(ErrorKind::Provider, "the provider blocked the answer")
                }))
            }
            _ => OutcomeAction::proceed(),
        }
    }

    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> ModelTurnAction {
        let answer = AssistantContent::concat_text(event.content);
        if event.finish_reason == Some(&FinishReason::Length)
            && json_in_text::<IgnoredAny>(&answer).is_err()
        {
            return ModelTurnAction::stop("the model's answer ran on too long and was cut off");
        }
        ModelTurnAction::Continue
    }
}

/// This stays per vendor because rig's catalog says a model keeps to a schema
/// even where its vendor's dialect drops the schema: DeepSeek's, Moonshot's,
/// Together's and Hugging Face's. Copilot relays to vendors that may not all
/// take one, and an OpenAI-compatible server may take none.
fn output_mode(vendor: &str, model_id: &str) -> OutputMode {
    match vendor {
        chatgpt::PROVIDER_NAME
        | copilot::PROVIDER_NAME
        | deepseek::PROVIDER_NAME
        | huggingface::PROVIDER_NAME
        | minimax::PROVIDER_NAME
        | moonshot::PROVIDER_NAME
        | openai_compatible::PROVIDER_NAME
        | together::PROVIDER_NAME => OutputMode::Prompted,
        // Vertex AI Gemini supports native structured outputs, while partner
        // routes (Claude rawPredict, OpenAI-compatible MaaS) can reject them.
        vertex::PROVIDER_NAME if !model_id.starts_with("gemini-") => OutputMode::Prompted,
        _ => OutputMode::Native,
    }
}

/// What else a request with a schema needs.
fn params(vendor: &str) -> Option<Value> {
    match vendor {
        // rig drops a DeepSeek schema, so DeepSeek is asked for JSON mode.
        deepseek::PROVIDER_NAME => Some(json!({"response_format": {"type": "json_object"}})),
        // Only hosts that keep to the schema serve the request.
        openrouter::PROVIDER_NAME => Some(json!({"provider": {"require_parameters": true}})),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object_schema(property_count: usize) -> schemars::Schema {
        let mut props = Map::new();
        let mut required = Vec::with_capacity(property_count);
        for i in 1..=property_count {
            let key = format!("p001_{i:02}");
            props.insert(key.clone(), json!({"type": "string"}));
            required.push(Value::String(key));
        }
        schemars::Schema::try_from(json!({
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": false,
        }))
        .expect("valid schema")
    }

    #[test]
    fn schema_property_count_detects_oversized_gemini_schemas() {
        let small = object_schema(GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES);
        let large = object_schema(GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES + 1);
        assert_eq!(
            schema_property_count(&small),
            GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES
        );
        assert!(schema_property_count(&large) > GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES);
        assert_eq!(
            output_mode(gemini::PROVIDER_NAME, "gemini-2.5-flash"),
            OutputMode::Native
        );
        assert_eq!(
            output_mode(vertex::PROVIDER_NAME, "gemini-2.5-flash"),
            OutputMode::Native
        );
        assert_eq!(
            output_mode(vertex::PROVIDER_NAME, "claude-sonnet-4"),
            OutputMode::Prompted
        );
    }
}

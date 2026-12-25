//! Provider-specific official limits and token estimation policies for
//! `Batching::Auto` and Official Batch APIs.
//!
//! Every limit in this module dynamically detects the active provider and
//! underlying transport/model family and follows its respective official API
//! documentation rather than one-size-fits-all heuristics:
//! - **Google Cloud Vertex AI (Gemini, Claude, and Model Garden MaaS)**:
//!   - Gemini 4 (`gemini-4-*`, `gemini-argon*`, `gemini-carbon*`, `gemini-hydrogen*`,
//!     `gemini-neon*`, `gemini-helium*`): unified 1,048,576-token context window
//!     shared across input + thinking + output, 65,536-token single foreground
//!     `generateContent` output segment cap, 1,120 tokens/image at default high
//!     resolution, max 3,000 images/prompt, 256 MB inline part / 500 MiB compressed
//!     payload on `global` (30 MiB on non-migrated regional endpoints).
//!   - Gemini 3 (`gemini-3*`, `*-latest`): separate 1,048,576 input and 65,536
//!     output limits, 1,120 tokens/image default resolution, max 3,000 images/prompt.
//!   - Gemini 2.5 and earlier: separate input/output limits, 258 tokens for images
//!     <= 384x384 or 768x768 tiling at 258 tokens/tile, max 3,000 images/prompt.
//!   - Structured output (`control-generated-output`): response schema counts toward
//!     input tokens; pairing `response_schema` with `application/json` is required
//!     for guaranteed valid JSON, bounded by `GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES`.
//!   - Vertex AI Anthropic Claude (`vertexai/claude-*`): max 100 images/request,
//!     5 MB max per image, 32 MB `rawPredict` payload limit (28 MiB safe JSON),
//!     `(w * h) / 750` vision tokens (~3.5 chars/token for Latin text).
//!   - Vertex AI OpenAI-compatible MaaS (`deepseek-ai/*`, `meta/*`, `qwen/*`,
//!     `zai-org/*`, `openai/*`, etc.): live/catalog context & output limits,
//!     28 MiB safe on `global` / 24 MiB on regional endpoints.
//! - **Gemini Developer API (`gcp.gemini`)**:
//!   - Dynamically checks whether the active credential routes to Vertex AI
//!     Express/OAuth vs `generativelanguage.googleapis.com`.
//!   - Generative Language API: max 3,600 images/prompt (`image-understanding.md`),
//!     100 MB inline data limit (90 MiB safe JSON), same Gemini 4 unified vs
//!     Gemini 2.5/3 separate context rules and image tokenization.
//! - **Anthropic Direct (`anthropic`)**:
//!   - Official Messages API docs: max 100 images/request, 5 MB/image, 32 MB
//!     standard Messages API request limit (28 MiB safe JSON), `(w * h) / 750`
//!     vision tokens, ~3.5 chars/token, free `/v1/messages/count_tokens`.
//! - **OpenRouter (`openrouter`)**:
//!   - Live `/api/v1/models` context & output limits; dynamically inspects the
//!     underlying provider slug (`anthropic/*`, `google/gemini-*`, `openai/*`,
//!     `x-ai/*`, `mistralai/*`, `deepseek/*`, etc.) for exact image tokenization,
//!     text ratio, unified vs separate context, and image count caps within
//!     OpenRouter's request payload bounds.
//! - **OpenAI (`openai`, `chatgpt`)**:
//!   - Unified context window, max 500 images/request, 20 MB/image, 50 MB request
//!     payload limit (45 MiB safe JSON), 512x512 high-detail vision tiling
//!     (`85 + 170 * tiles`), free `/v1/responses/input_tokens` on `openai`.
//! - **Groq (`groq`), Mistral (`mistral`), xAI (`xai`, `grok`), DeepSeek (`deepseek`),
//!   and other hosted / local providers**:
//!   - Official per-provider documented image, payload, and context bounds.

use rig_core::{
    catalog::ModelSpec,
    completion::{Effort, Reasoning},
    providers::{
        anthropic, chatgpt, deepseek, gemini, groq, mistral, openai, openrouter,
        registry::ProviderId, xai,
    },
};

use crate::{
    KOHARU, ModelAutoBatchPolicy,
    hosted::{grok, vertex},
    model::{GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES, GenerationSettings},
};

/// Default upper bound on texts per auto-packed batch for providers without a
/// stricter structured-output schema state cap, keeping output JSON focused and
/// avoiding quality drift on very long pages.
pub const DEFAULT_AUTO_MAX_TEXTS: usize = 200;

/// Single foreground `generateContent` / `streamGenerateContent` output segment
/// limit documented for Gemini 4 models (longer decodes require continuation
/// tokens / background Interactions).
const GEMINI_4_SINGLE_TURN_OUTPUT_CAP: u64 = 65_536;

/// Effective Gemini transport when dynamically resolving `gcp.gemini` routes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeminiRouteHint {
    GenerativeLanguage,
    VertexExpress,
    VertexOAuth,
}

/// How a provider's vision encoder converts an `(width, height)` image into tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageTokenModel {
    /// Gemini 3 and Gemini 4 default high resolution: 1,120 tokens per image.
    Gemini3Default,
    /// Gemini 2.5 and earlier: 258 tokens if both dimensions <= 384px, otherwise
    /// tiled using crop unit `floor(min(w, h) / 1.5)` at 258 tokens per tile.
    Gemini25Tiled,
    /// Anthropic Claude vision: scale to <= 1568px longest edge (~1.15MP), then
    /// `ceil((w * h) / 750)`.
    AnthropicVision,
    /// OpenAI high-detail vision: fit inside 2048x2048, scale shortest side to
    /// 768px, then `85 + 170 * ceil(w / 512) * ceil(h / 512)`.
    OpenAiHighDetail,
    /// Fixed per-image token cost (e.g., Koharu local Qwen-VL / Index-Translate).
    Fixed(u64),
}

impl ImageTokenModel {
    /// Estimates the token cost of a single image with dimensions `(width, height)`.
    #[must_use]
    pub fn estimate(self, width: u32, height: u32) -> u64 {
        let (w, h) = (width.max(1), height.max(1));
        match self {
            Self::Gemini3Default => 1_120,
            Self::Gemini25Tiled => {
                if w <= 384 && h <= 384 {
                    258
                } else {
                    let crop = ((f64::from(w.min(h)) / 1.5).floor() as u32).max(1);
                    let tiles = u64::from(w.div_ceil(crop)) * u64::from(h.div_ceil(crop));
                    258u64.saturating_mul(tiles.max(1))
                }
            }
            Self::AnthropicVision => {
                let (mut sw, mut sh) = (f64::from(w), f64::from(h));
                let max_side = sw.max(sh);
                if max_side > 1568.0 {
                    let scale = 1568.0 / max_side;
                    sw *= scale;
                    sh *= scale;
                }
                let pixels = sw * sh;
                if pixels > 1_150_000.0 {
                    let scale = (1_150_000.0 / pixels).sqrt();
                    sw *= scale;
                    sh *= scale;
                }
                ((sw * sh) / 750.0).ceil().max(1.0) as u64
            }
            Self::OpenAiHighDetail => {
                let (mut sw, mut sh) = (f64::from(w), f64::from(h));
                let max_side = sw.max(sh);
                if max_side > 2048.0 {
                    let scale = 2048.0 / max_side;
                    sw *= scale;
                    sh *= scale;
                }
                let min_side = sw.min(sh);
                if min_side > 768.0 {
                    let scale = 768.0 / min_side;
                    sw *= scale;
                    sh *= scale;
                }
                let tiles_x = (sw / 512.0).ceil().max(1.0) as u64;
                let tiles_y = (sh / 512.0).ceil().max(1.0) as u64;
                85u64.saturating_add(170u64.saturating_mul(tiles_x * tiles_y))
            }
            Self::Fixed(tokens) => tokens,
        }
    }
}

/// Official provider- and model-specific constraints used to pack `Batching::Auto`
/// requests safely without violating context, output, image, payload, or schema limits.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoBatchPolicy {
    pub vendor: String,
    pub model_id: String,
    /// Human-readable detected provider/wire label shown in UI & diagnostics.
    pub provider_label: String,
    /// Maximum input (or unified) context tokens.
    pub input_token_limit: Option<u64>,
    /// Maximum output tokens allowed in a single foreground response.
    pub output_token_limit: Option<u64>,
    /// Whether input, thinking, and output tokens share `input_token_limit`.
    pub unified_context: bool,
    /// Tokens reserved inside the output budget for internal reasoning / thinking.
    pub thinking_reserve_tokens: u64,
    /// User-configured per-page `max_tokens` override, if any.
    pub user_max_tokens_per_page: Option<u64>,
    /// Maximum number of images permitted in one request.
    pub max_images_per_request: Option<usize>,
    /// Maximum single inline image byte size (raw or base64 per provider doc).
    pub max_inline_image_bytes: Option<usize>,
    /// Safe uncompressed JSON request body byte limit (base64 overhead included).
    pub max_request_bytes: Option<usize>,
    /// Maximum text keys per request to stay within native structured-output schema
    /// limits (or quality cap when unconstrained).
    pub max_texts_per_request: usize,
    /// Whether this provider keeps strict native `response_schema` up to
    /// `max_texts_per_request`.
    pub enforces_native_schema_cap: bool,
    /// Official local image token estimation model (used as initial estimate and
    /// fallback when a remote token-count API is unavailable).
    pub image_tokens: ImageTokenModel,
    /// Approximate characters per token for ASCII/Latin text (4.0 for Gemini/OpenAI,
    /// 3.5 for Claude).
    pub chars_per_latin_token: f64,
    /// Whether the provider exposes a free token-counting API endpoint.
    pub supports_remote_token_count: bool,
    /// Whether the model accepts image inputs.
    pub supports_image: bool,
}

impl AutoBatchPolicy {
    /// Builds an [`AutoBatchPolicy`] from a catalog/runtime [`ModelSpec`], optional
    /// provider location (relevant for Vertex AI global vs regional payload limits),
    /// reasoning configuration, and generation settings.
    #[must_use]
    pub fn for_spec(
        spec: &ModelSpec,
        location: Option<&str>,
        reasoning: Option<Reasoning>,
        generation: &GenerationSettings,
    ) -> Self {
        Self::for_spec_with_route(spec, location, None, reasoning, generation)
    }

    /// Like [`AutoBatchPolicy::for_spec`], taking an optional live Gemini route
    /// hint so `gcp.gemini` credentials that route through Vertex AI strictly
    /// inherit official Vertex AI limits rather than Gemini Developer API limits.
    #[must_use]
    pub fn for_spec_with_route(
        spec: &ModelSpec,
        location: Option<&str>,
        gemini_route: Option<GeminiRouteHint>,
        reasoning: Option<Reasoning>,
        generation: &GenerationSettings,
    ) -> Self {
        let vendor = spec.provider.vendor();
        let id = spec.id.as_str();
        let catalog_input = spec.input_limit().or(spec.context_window).map(u64::from);
        let catalog_output = spec
            .output_limit()
            .or(spec.max_output_tokens)
            .map(u64::from);
        let user_max_tokens_per_page = generation.max_tokens.filter(|&n| n > 0).map(u64::from);
        let is_global_vertex = location
            .map(str::trim)
            .filter(|loc| !loc.is_empty())
            .is_none_or(|loc| {
                loc.eq_ignore_ascii_case("global")
                    || loc.eq_ignore_ascii_case("us")
                    || loc.eq_ignore_ascii_case("eu")
            });

        // Dynamically detect `gcp.gemini` credentials routing through Vertex AI.
        let effective_vertex_gemini = (vendor == vertex::PROVIDER_NAME && is_gemini_model(id))
            || (vendor == gemini::PROVIDER_NAME
                && matches!(
                    gemini_route,
                    Some(GeminiRouteHint::VertexExpress | GeminiRouteHint::VertexOAuth)
                ));

        if effective_vertex_gemini {
            let is_v4 = is_gemini_4(id);
            let is_v3_plus = is_v4 || is_gemini_3(id);
            let input_token_limit = catalog_input.or(Some(1_048_576));
            let raw_output = catalog_output.or(Some(65_536));
            let output_token_limit = if is_v4 {
                raw_output.map(|out| out.min(GEMINI_4_SINGLE_TURN_OUTPUT_CAP))
            } else {
                raw_output
            };
            let max_images = gemini_max_images(id, true);
            let payload_cap = if is_global_vertex
                || matches!(gemini_route, Some(GeminiRouteHint::VertexExpress))
            {
                // Official Vertex AI GenerateContent: 256 MB inline part / 500 MiB compressed.
                // Uncompressed base64 JSON stays safely under 192 MiB.
                192 * 1024 * 1024
            } else {
                // Non-migrated regional Vertex endpoints enforce a 30 MiB inline limit.
                24 * 1024 * 1024
            };
            let thinking = thinking_reserve(
                vertex::PROVIDER_NAME,
                id,
                spec.reasoning.supported(),
                reasoning,
                output_token_limit,
            );
            let provider_label = match gemini_route {
                Some(GeminiRouteHint::VertexExpress) => "Google Vertex AI (Express)",
                _ => "Google Vertex AI (Gemini)",
            };
            return Self {
                vendor: vendor.to_owned(),
                model_id: id.to_owned(),
                provider_label: provider_label.to_owned(),
                input_token_limit,
                output_token_limit,
                unified_context: is_v4,
                thinking_reserve_tokens: thinking,
                user_max_tokens_per_page,
                max_images_per_request: Some(max_images),
                max_inline_image_bytes: Some(payload_cap),
                max_request_bytes: Some(payload_cap),
                max_texts_per_request: GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES,
                enforces_native_schema_cap: true,
                image_tokens: if is_v3_plus {
                    ImageTokenModel::Gemini3Default
                } else {
                    ImageTokenModel::Gemini25Tiled
                },
                chars_per_latin_token: 4.0,
                supports_remote_token_count: true,
                supports_image: spec.input.image,
            };
        }

        if vendor == vertex::PROVIDER_NAME {
            if id.starts_with("claude-") {
                let input_token_limit = catalog_input.or(Some(200_000));
                let output_token_limit = catalog_output.or(Some(64_000));
                let thinking = thinking_reserve(
                    vendor,
                    id,
                    spec.reasoning.supported(),
                    reasoning,
                    output_token_limit,
                );
                return Self {
                    vendor: vendor.to_owned(),
                    model_id: id.to_owned(),
                    provider_label: "Google Vertex AI (Claude)".to_owned(),
                    input_token_limit,
                    output_token_limit,
                    unified_context: true,
                    thinking_reserve_tokens: thinking,
                    user_max_tokens_per_page,
                    // Official Vertex AI Claude docs: max 100 images/request, 5 MB/image.
                    max_images_per_request: Some(100),
                    max_inline_image_bytes: Some(5 * 1024 * 1024),
                    // Safely under Vertex AI rawPredict 32 MB request ceiling.
                    max_request_bytes: Some(28 * 1024 * 1024),
                    max_texts_per_request: DEFAULT_AUTO_MAX_TEXTS,
                    enforces_native_schema_cap: false,
                    image_tokens: ImageTokenModel::AnthropicVision,
                    chars_per_latin_token: 3.5,
                    supports_remote_token_count: true,
                    supports_image: spec.input.image,
                };
            }
            // Vertex AI OpenAI-compatible Model Garden MaaS (DeepSeek, Llama,
            // Qwen, GLM, Kimi, Gemma, GPT-OSS, etc.)
            let thinking = thinking_reserve(
                vendor,
                id,
                spec.reasoning.supported(),
                reasoning,
                catalog_output,
            );
            let payload_cap = if is_global_vertex {
                28 * 1024 * 1024
            } else {
                24 * 1024 * 1024
            };
            return Self {
                vendor: vendor.to_owned(),
                model_id: id.to_owned(),
                provider_label: "Google Vertex AI (Model Garden MaaS)".to_owned(),
                input_token_limit: catalog_input,
                output_token_limit: catalog_output,
                unified_context: true,
                thinking_reserve_tokens: thinking,
                user_max_tokens_per_page,
                max_images_per_request: spec.input.image.then_some(32),
                max_inline_image_bytes: Some(10 * 1024 * 1024),
                max_request_bytes: Some(payload_cap),
                max_texts_per_request: DEFAULT_AUTO_MAX_TEXTS,
                enforces_native_schema_cap: false,
                image_tokens: ImageTokenModel::OpenAiHighDetail,
                chars_per_latin_token: 4.0,
                supports_remote_token_count: false,
                supports_image: spec.input.image,
            };
        }

        if vendor == gemini::PROVIDER_NAME {
            let is_v4 = is_gemini_4(id);
            let is_v3_plus = is_v4 || is_gemini_3(id);
            let input_token_limit = catalog_input.or(Some(1_048_576));
            let raw_output = catalog_output.or(Some(65_536));
            let output_token_limit = if is_v4 {
                raw_output.map(|out| out.min(GEMINI_4_SINGLE_TURN_OUTPUT_CAP))
            } else {
                raw_output
            };
            let thinking = thinking_reserve(
                vendor,
                id,
                spec.reasoning.supported(),
                reasoning,
                output_token_limit,
            );
            return Self {
                vendor: vendor.to_owned(),
                model_id: id.to_owned(),
                provider_label: "Gemini Developer API".to_owned(),
                input_token_limit,
                output_token_limit,
                unified_context: is_v4,
                thinking_reserve_tokens: thinking,
                user_max_tokens_per_page,
                // Official Gemini Developer API `image-understanding.md`: 3,600 images/request.
                max_images_per_request: Some(gemini_max_images(id, false)),
                // Official Gemini API `file-input-methods.md` (Jan 2026): 100 MB inline data limit.
                max_inline_image_bytes: Some(90 * 1024 * 1024),
                max_request_bytes: Some(90 * 1024 * 1024),
                max_texts_per_request: GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES,
                enforces_native_schema_cap: true,
                image_tokens: if is_v3_plus {
                    ImageTokenModel::Gemini3Default
                } else {
                    ImageTokenModel::Gemini25Tiled
                },
                chars_per_latin_token: 4.0,
                supports_remote_token_count: true,
                supports_image: spec.input.image,
            };
        }

        if vendor == anthropic::PROVIDER_NAME {
            let input_token_limit = catalog_input.or(Some(200_000));
            let output_token_limit = catalog_output.or(Some(64_000));
            let thinking = thinking_reserve(
                vendor,
                id,
                spec.reasoning.supported(),
                reasoning,
                output_token_limit,
            );
            return Self {
                vendor: vendor.to_owned(),
                model_id: id.to_owned(),
                provider_label: "Anthropic Messages API".to_owned(),
                input_token_limit,
                output_token_limit,
                unified_context: true,
                thinking_reserve_tokens: thinking,
                user_max_tokens_per_page,
                // Official Anthropic Messages API docs: max 100 images/request,
                // 5 MB/image, 32 MB standard Messages API payload (28 MiB safe JSON).
                max_images_per_request: Some(100),
                max_inline_image_bytes: Some(5 * 1024 * 1024),
                max_request_bytes: Some(28 * 1024 * 1024),
                max_texts_per_request: DEFAULT_AUTO_MAX_TEXTS,
                enforces_native_schema_cap: false,
                image_tokens: ImageTokenModel::AnthropicVision,
                chars_per_latin_token: 3.5,
                supports_remote_token_count: true,
                supports_image: spec.input.image,
            };
        }

        if vendor == openrouter::PROVIDER_NAME {
            // Official OpenRouter docs + dynamic underlying provider detection from model slug.
            let lower = id.to_ascii_lowercase();
            let (upstream_vendor, upstream_id) = lower.split_once('/').unwrap_or(("", &lower));
            let (
                provider_label,
                unified_context,
                max_images,
                max_image_bytes,
                image_tokens,
                chars_per_latin_token,
                max_texts,
                enforces_schema,
                effective_output,
            ) = match upstream_vendor {
                "anthropic" => (
                    "OpenRouter (Anthropic)",
                    true,
                    spec.input.image.then_some(100),
                    Some(5 * 1024 * 1024),
                    ImageTokenModel::AnthropicVision,
                    3.5,
                    DEFAULT_AUTO_MAX_TEXTS,
                    false,
                    catalog_output,
                ),
                "google" if is_gemini_model(upstream_id) => {
                    let is_v4 = is_gemini_4(upstream_id);
                    let is_v3_plus = is_v4 || is_gemini_3(upstream_id);
                    let out = if is_v4 {
                        catalog_output.map(|o| o.min(GEMINI_4_SINGLE_TURN_OUTPUT_CAP))
                    } else {
                        catalog_output
                    };
                    (
                        "OpenRouter (Google Gemini)",
                        is_v4,
                        spec.input
                            .image
                            .then_some(gemini_max_images(upstream_id, true)),
                        Some(20 * 1024 * 1024),
                        if is_v3_plus {
                            ImageTokenModel::Gemini3Default
                        } else {
                            ImageTokenModel::Gemini25Tiled
                        },
                        4.0,
                        GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES,
                        false,
                        out,
                    )
                }
                "openai" => (
                    "OpenRouter (OpenAI)",
                    true,
                    spec.input.image.then_some(500),
                    Some(20 * 1024 * 1024),
                    ImageTokenModel::OpenAiHighDetail,
                    4.0,
                    DEFAULT_AUTO_MAX_TEXTS,
                    false,
                    catalog_output,
                ),
                "x-ai" => (
                    "OpenRouter (xAI)",
                    true,
                    spec.input.image.then_some(10),
                    Some(20 * 1024 * 1024),
                    ImageTokenModel::OpenAiHighDetail,
                    4.0,
                    DEFAULT_AUTO_MAX_TEXTS,
                    false,
                    catalog_output,
                ),
                "mistralai" => (
                    "OpenRouter (Mistral)",
                    true,
                    spec.input.image.then_some(8),
                    Some(10 * 1024 * 1024),
                    ImageTokenModel::OpenAiHighDetail,
                    4.0,
                    DEFAULT_AUTO_MAX_TEXTS,
                    false,
                    catalog_output,
                ),
                "deepseek" => (
                    "OpenRouter (DeepSeek)",
                    true,
                    spec.input.image.then_some(16),
                    Some(10 * 1024 * 1024),
                    ImageTokenModel::OpenAiHighDetail,
                    4.0,
                    DEFAULT_AUTO_MAX_TEXTS,
                    false,
                    catalog_output,
                ),
                _ => (
                    "OpenRouter",
                    true,
                    spec.input.image.then_some(32),
                    Some(10 * 1024 * 1024),
                    ImageTokenModel::OpenAiHighDetail,
                    4.0,
                    DEFAULT_AUTO_MAX_TEXTS,
                    false,
                    catalog_output,
                ),
            };
            let thinking = thinking_reserve(
                match upstream_vendor {
                    "anthropic" => anthropic::PROVIDER_NAME,
                    "google" => gemini::PROVIDER_NAME,
                    _ => vendor,
                },
                upstream_id,
                spec.reasoning.supported(),
                reasoning,
                effective_output,
            );
            return Self {
                vendor: vendor.to_owned(),
                model_id: id.to_owned(),
                provider_label: provider_label.to_owned(),
                input_token_limit: catalog_input,
                output_token_limit: effective_output,
                unified_context,
                thinking_reserve_tokens: thinking,
                user_max_tokens_per_page,
                max_images_per_request: max_images,
                max_inline_image_bytes: max_image_bytes,
                // OpenRouter request body limit across routed upstream gateways.
                max_request_bytes: Some(24 * 1024 * 1024),
                max_texts_per_request: max_texts,
                enforces_native_schema_cap: enforces_schema,
                image_tokens,
                chars_per_latin_token,
                supports_remote_token_count: false,
                supports_image: spec.input.image,
            };
        }

        if vendor == openai::PROVIDER_NAME || vendor == chatgpt::PROVIDER_NAME {
            let thinking = thinking_reserve(
                vendor,
                id,
                spec.reasoning.supported(),
                reasoning,
                catalog_output,
            );
            return Self {
                vendor: vendor.to_owned(),
                model_id: id.to_owned(),
                provider_label: if vendor == openai::PROVIDER_NAME {
                    "OpenAI API".to_owned()
                } else {
                    "ChatGPT".to_owned()
                },
                input_token_limit: catalog_input,
                output_token_limit: catalog_output,
                unified_context: true,
                thinking_reserve_tokens: thinking,
                user_max_tokens_per_page,
                // Official OpenAI Vision docs: up to 500 images, 20 MB/image, 50 MB request.
                max_images_per_request: spec.input.image.then_some(500),
                max_inline_image_bytes: Some(20 * 1024 * 1024),
                max_request_bytes: Some(45 * 1024 * 1024),
                max_texts_per_request: DEFAULT_AUTO_MAX_TEXTS,
                enforces_native_schema_cap: false,
                image_tokens: ImageTokenModel::OpenAiHighDetail,
                chars_per_latin_token: 4.0,
                supports_remote_token_count: vendor == openai::PROVIDER_NAME,
                supports_image: spec.input.image,
            };
        }

        if vendor == KOHARU {
            let thinking = thinking_reserve(
                vendor,
                id,
                spec.reasoning.supported(),
                reasoning,
                catalog_output,
            );
            return Self {
                vendor: vendor.to_owned(),
                model_id: id.to_owned(),
                provider_label: "Koharu Local".to_owned(),
                input_token_limit: catalog_input,
                output_token_limit: catalog_output,
                unified_context: true,
                thinking_reserve_tokens: thinking,
                user_max_tokens_per_page,
                max_images_per_request: None,
                max_inline_image_bytes: None,
                max_request_bytes: None,
                max_texts_per_request: DEFAULT_AUTO_MAX_TEXTS,
                enforces_native_schema_cap: false,
                image_tokens: ImageTokenModel::Fixed(1_120),
                chars_per_latin_token: 4.0,
                supports_remote_token_count: false,
                supports_image: spec.input.image,
            };
        }

        // Other hosted & local-server providers with documented official image/payload bounds.
        let (provider_label, max_images, max_image_bytes, max_req_bytes) = match vendor {
            v if v == groq::PROVIDER_NAME => (
                "Groq API",
                spec.input.image.then_some(5),
                Some(4 * 1024 * 1024),
                Some(16 * 1024 * 1024),
            ),
            v if v == mistral::PROVIDER_NAME => (
                "Mistral AI API",
                spec.input.image.then_some(8),
                Some(10 * 1024 * 1024),
                Some(24 * 1024 * 1024),
            ),
            v if v == xai::PROVIDER_NAME || v == grok::PROVIDER_NAME => (
                "xAI API",
                spec.input.image.then_some(10),
                Some(20 * 1024 * 1024),
                Some(24 * 1024 * 1024),
            ),
            v if v == deepseek::PROVIDER_NAME => {
                ("DeepSeek API", None, None, Some(18 * 1024 * 1024))
            }
            "ollama" => ("Ollama (Local)", spec.input.image.then_some(16), None, None),
            "lmstudio" => (
                "LM Studio (Local)",
                spec.input.image.then_some(16),
                None,
                None,
            ),
            "openai-compatible" => (
                "OpenAI-Compatible",
                spec.input.image.then_some(32),
                Some(10 * 1024 * 1024),
                Some(24 * 1024 * 1024),
            ),
            _ => (
                vendor,
                spec.input.image.then_some(32),
                Some(10 * 1024 * 1024),
                Some(18 * 1024 * 1024),
            ),
        };
        let thinking = thinking_reserve(
            vendor,
            id,
            spec.reasoning.supported(),
            reasoning,
            catalog_output,
        );
        Self {
            vendor: vendor.to_owned(),
            model_id: id.to_owned(),
            provider_label: provider_label.to_owned(),
            input_token_limit: catalog_input,
            output_token_limit: catalog_output,
            unified_context: true,
            thinking_reserve_tokens: thinking,
            user_max_tokens_per_page,
            max_images_per_request: max_images,
            max_inline_image_bytes: max_image_bytes,
            max_request_bytes: max_req_bytes,
            max_texts_per_request: DEFAULT_AUTO_MAX_TEXTS,
            enforces_native_schema_cap: false,
            image_tokens: ImageTokenModel::OpenAiHighDetail,
            chars_per_latin_token: 4.0,
            supports_remote_token_count: false,
            supports_image: spec.input.image,
        }
    }

    /// Resolves the [`AutoBatchPolicy`] for a `vendor/model` reference without
    /// connecting to the provider (used by the scheduler for early dispatch sizing).
    #[must_use]
    pub fn for_reference(
        reference: &str,
        location: Option<&str>,
        reasoning: Option<Reasoning>,
        generation: &GenerationSettings,
    ) -> Option<Self> {
        Self::for_reference_with_route(reference, location, None, reasoning, generation)
    }

    /// Like [`AutoBatchPolicy::for_reference`], passing an optional live Gemini route hint.
    #[must_use]
    pub fn for_reference_with_route(
        reference: &str,
        location: Option<&str>,
        gemini_route: Option<GeminiRouteHint>,
        reasoning: Option<Reasoning>,
        generation: &GenerationSettings,
    ) -> Option<Self> {
        let (vendor, id) = reference.split_once('/')?;
        if vendor == KOHARU {
            let spec = crate::local::specs()
                .into_iter()
                .find(|spec| spec.reference() == reference || spec.id == id)?;
            return Some(Self::for_spec_with_route(
                &spec,
                location,
                gemini_route,
                reasoning,
                generation,
            ));
        }
        let catalog = crate::hosted::catalog::current();
        let spec = ProviderId::catalog(vendor)
            .and_then(|provider| crate::hosted::catalog::lookup_spec(&catalog, provider, id))
            .or_else(|| {
                catalog.resolve(reference).ok().map(|resolved| {
                    let mut spec = resolved.spec.clone();
                    spec.id = id.to_owned();
                    spec
                })
            })
            .or_else(|| {
                let provider =
                    ProviderId::catalog(vendor).or_else(|| ProviderId::declare(vendor).ok())?;
                Some(ModelSpec::new(provider, id))
            })?;
        Some(Self::for_spec_with_route(
            &spec,
            location,
            gemini_route,
            reasoning,
            generation,
        ))
    }

    /// Compact IPC summary shown in Translation settings when `Batching::Auto` is active.
    #[must_use]
    pub fn summary(&self) -> ModelAutoBatchPolicy {
        ModelAutoBatchPolicy {
            provider_label: self.provider_label.clone(),
            remote_token_count: self.supports_remote_token_count,
            unified_context: self.unified_context,
            max_images: self
                .max_images_per_request
                .and_then(|n| u32::try_from(n).ok()),
            max_texts: self.max_texts_per_request as u32,
            max_request_mb: self
                .max_request_bytes
                .map(|bytes| (bytes / (1024 * 1024)).max(1) as u32),
        }
    }

    /// Responsive streaming page window while OCR is still producing pages,
    /// respecting the detected provider's official per-request image cap.
    #[must_use]
    pub fn stream_page_target(&self, vision: bool) -> usize {
        let base = if self.enforces_native_schema_cap {
            // Gemini native schema caps at 64 text blocks per call (~4-6 dense pages).
            6
        } else if self.input_token_limit.is_some_and(|ctx| ctx >= 200_000) {
            8
        } else {
            6
        };
        if vision
            && self.supports_image
            && let Some(max_images) = self.max_images_per_request
        {
            return base.min(max_images.max(1));
        }
        base
    }

    /// Estimates text tokens using official per-provider character ratios for
    /// ASCII/Latin text while accurately weighting CJK/non-ASCII scripts (~1.5
    /// tokens per CJK character instead of the 4-chars/token underestimate).
    #[must_use]
    pub fn estimate_text_tokens(&self, text: &str) -> u64 {
        let mut latin_chars = 0usize;
        let mut cjk_chars = 0usize;
        let mut other_non_ascii = 0usize;
        for ch in text.chars() {
            if ch.is_ascii() {
                latin_chars += 1;
            } else if is_cjk_char(ch) {
                cjk_chars += 1;
            } else {
                other_non_ascii += 1;
            }
        }
        let latin_tokens = (latin_chars as f64) / self.chars_per_latin_token.max(1.0);
        let cjk_tokens = (cjk_chars as f64) * 1.5;
        let other_tokens = (other_non_ascii as f64) * 0.75;
        (latin_tokens + cjk_tokens + other_tokens).ceil() as u64
    }

    /// Estimates the visible output tokens needed to translate `texts` into a
    /// JSON object keyed with `pXX_YY` keys, including cross-language expansion.
    #[must_use]
    pub fn estimate_output_tokens(&self, texts: &[String]) -> u64 {
        let mut total = 8u64; // outer braces and whitespace
        for text in texts {
            let source_tokens = self.estimate_text_tokens(text);
            // Key + JSON framing (~8 tokens) plus up to 1.8x expansion (e.g. concise
            // Japanese/Chinese into English or European languages), floor 16 tokens.
            let expanded = ((source_tokens as f64) * 1.8).ceil() as u64;
            total = total.saturating_add(expanded.max(16).saturating_add(8));
        }
        total
    }

    /// Estimates the input token overhead of the JSON response schema for `key_count`
    /// required string properties (Vertex AI docs: "The size of your response schema
    /// counts towards the input token limit").
    #[must_use]
    pub fn estimate_schema_tokens(&self, key_count: usize) -> u64 {
        if key_count == 0 {
            return 0;
        }
        // Each property contributes `"p01_01":{"type":"string"},` plus `"p01_01",`
        // in `required` (~40 ASCII bytes ≈ 10-12 tokens per key).
        let bytes = 96usize.saturating_add(key_count.saturating_mul(42));
        ((bytes as f64) / self.chars_per_latin_token.max(1.0)).ceil() as u64
    }

    /// Effective output token limit for a batch of `pages` pages (accounting for
    /// both the model's single-turn ceiling and any user `max_tokens` per page).
    #[must_use]
    pub fn effective_output_limit(&self, pages: usize) -> Option<u64> {
        let pages = pages.max(1) as u64;
        match (self.output_token_limit, self.user_max_tokens_per_page) {
            (Some(model_cap), Some(per_page)) => {
                Some(per_page.saturating_mul(pages).min(model_cap))
            }
            (Some(model_cap), None) => Some(model_cap),
            (None, Some(per_page)) => Some(per_page.saturating_mul(pages).min(65_536)),
            (None, None) => None,
        }
    }

    /// Available visible-output token budget (excluding thinking reserve and a
    /// 15% safety margin so generation never stops with `finish_reason: MAX_TOKENS`).
    #[must_use]
    pub fn visible_output_budget(&self, pages: usize) -> Option<u64> {
        let limit = self.effective_output_limit(pages)?;
        let after_thinking = limit.saturating_sub(self.thinking_reserve_tokens);
        Some(after_thinking.saturating_mul(85) / 100)
    }

    /// Maximum allowable input tokens for a request expecting `expected_output_tokens`
    /// visible output tokens, keeping a 10% safety headroom under the model's context
    /// limit and honoring unified input+thinking+output context windows (Gemini 4,
    /// OpenAI, Claude, local models) vs separate input/output windows (Gemini 2.5/3).
    #[must_use]
    pub fn max_input_tokens(&self, expected_output_tokens: u64) -> Option<u64> {
        let context = self.input_token_limit?;
        // 10% safety buffer for framing/tokenizer variance.
        let safe_context = context.saturating_mul(90) / 100;
        if self.unified_context {
            let output_reservation = expected_output_tokens
                .saturating_add(self.thinking_reserve_tokens)
                .min(safe_context / 2);
            Some(safe_context.saturating_sub(output_reservation))
        } else {
            Some(safe_context)
        }
    }
}

/// Resolves the [`AutoBatchPolicy`] for `spec`, reading any configured provider
/// location (e.g. `[providers.vertexai].location`) from `koharu_config`.
#[must_use]
pub fn auto_batch_policy(
    spec: &ModelSpec,
    reasoning: Option<Reasoning>,
    generation: &GenerationSettings,
) -> AutoBatchPolicy {
    let location = crate::hosted::provider_location(spec.provider.vendor());
    AutoBatchPolicy::for_spec(spec, location.as_deref(), reasoning, generation)
}

/// Async version of [`auto_batch_policy`] that also inspects live credential
/// routing (e.g., whether `gcp.gemini` routes to Vertex AI Express/OAuth vs
/// Generative Language API) so `Batching::Auto` dynamically applies the exact
/// active provider's official limits.
pub async fn auto_batch_policy_async(
    spec: &ModelSpec,
    reasoning: Option<Reasoning>,
    generation: &GenerationSettings,
) -> AutoBatchPolicy {
    let vendor = spec.provider.vendor();
    let location = crate::hosted::provider_location(vendor);
    let gemini_route =
        crate::hosted::live_gemini_route_hint_for_model(vendor, Some(spec.id.as_str())).await;
    AutoBatchPolicy::for_spec_with_route(
        spec,
        location.as_deref(),
        gemini_route,
        reasoning,
        generation,
    )
}

/// Resolves the [`AutoBatchPolicy`] for a `vendor/model` reference, reading any
/// configured provider location from `koharu_config`.
#[must_use]
pub fn auto_batch_policy_for_reference(
    reference: &str,
    reasoning: Option<Reasoning>,
    generation: &GenerationSettings,
) -> Option<AutoBatchPolicy> {
    let vendor = reference.split_once('/').map(|(v, _)| v)?;
    let location = crate::hosted::provider_location(vendor);
    AutoBatchPolicy::for_reference(reference, location.as_deref(), reasoning, generation)
}

/// Async version of [`auto_batch_policy_for_reference`] with dynamic live route
/// detection (Vertex AI Express/OAuth vs Gemini Developer API, OpenRouter, etc.).
pub async fn auto_batch_policy_for_reference_async(
    reference: &str,
    reasoning: Option<Reasoning>,
    generation: &GenerationSettings,
) -> Option<AutoBatchPolicy> {
    let (vendor, model_id) = reference.split_once('/')?;
    let location = crate::hosted::provider_location(vendor);
    let gemini_route =
        crate::hosted::live_gemini_route_hint_for_model(vendor, Some(model_id)).await;
    AutoBatchPolicy::for_reference_with_route(
        reference,
        location.as_deref(),
        gemini_route,
        reasoning,
        generation,
    )
}

pub(crate) fn is_gemini_model(id: &str) -> bool {
    id.starts_with("gemini-")
}

/// Whether `id` is a Gemini 4 family model (unified 1M input+thinking+output
/// context window, 65,536-token single foreground segment).
pub(crate) fn is_gemini_4(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    lower.starts_with("gemini-4-")
        || lower.starts_with("gemini-argon")
        || lower.starts_with("gemini-carbon")
        || lower.starts_with("gemini-hydrogen")
        || lower.starts_with("gemini-neon")
        || lower.starts_with("gemini-helium")
}

/// Whether `id` is a Gemini 3.6+ model (per official Gemini/Vertex docs,
/// Gemini 3.6+ and Gemini 4 ignore sampling overrides `temperature`/`topP`/`topK`).
pub(crate) fn is_gemini_36_plus(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    lower.starts_with("gemini-3.6")
        || lower.starts_with("gemini-3.7")
        || lower.starts_with("gemini-3.8")
        || lower.starts_with("gemini-3.9")
        || lower.starts_with("gemini-3-6")
        || lower.starts_with("gemini-3-7")
        || lower.starts_with("gemini-3-8")
        || lower.starts_with("gemini-3-9")
}

/// Whether `id` is a Gemini 3 family model (1,120 default image tokens, separate
/// 1M input + 64K output windows).
pub(crate) fn is_gemini_3(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    lower.starts_with("gemini-3")
        || lower == "gemini-flash-latest"
        || lower == "gemini-flash-lite-latest"
        || lower == "gemini-pro-latest"
}

fn gemini_max_images(id: &str, vertex_ai: bool) -> usize {
    let lower = id.to_ascii_lowercase();
    if lower.contains("omni") {
        10
    } else if lower.contains("2.5-flash-image") {
        3
    } else if lower.contains("-image") || lower.contains("nano-banana") {
        14
    } else if vertex_ai {
        3_000
    } else {
        3_600
    }
}

fn thinking_reserve(
    vendor: &str,
    id: &str,
    supports_reasoning: bool,
    reasoning: Option<Reasoning>,
    output_limit: Option<u64>,
) -> u64 {
    if !supports_reasoning {
        return 0;
    }
    let raw = match reasoning {
        Some(Reasoning::Off) => 0,
        Some(Reasoning::Effort(Effort::Minimal)) => 1_024,
        Some(Reasoning::Effort(Effort::Low)) => 4_096,
        Some(Reasoning::Effort(Effort::Medium)) => 8_192,
        Some(Reasoning::Effort(Effort::High)) => 16_384,
        Some(Reasoning::Effort(Effort::XHigh)) => 24_576,
        None => default_thinking_reserve(vendor, id),
        _ => 8_192,
    };
    match output_limit {
        Some(limit) => raw.min(limit / 2),
        None => raw,
    }
}

/// Default thinking token headroom from official Vertex AI / provider model tables
/// when the user leaves reasoning at "Provider default".
fn default_thinking_reserve(vendor: &str, id: &str) -> u64 {
    let lower = id.to_ascii_lowercase();
    if (vendor == vertex::PROVIDER_NAME || vendor == gemini::PROVIDER_NAME)
        && is_gemini_model(&lower)
    {
        if lower.contains("flash-lite") && (lower.contains("3.1") || lower.contains("3.5")) {
            // Gemini 3.1/3.5 Flash-Lite default to MINIMAL thinking.
            return 1_024;
        }
        if lower.contains("4-neon")
            || lower.contains("4-hydrogen")
            || lower.contains("helium")
            || lower.contains("3.1-pro")
            || lower.contains("3-flash")
        {
            // Official Vertex AI docs: default thinking_level = HIGH.
            return 16_384;
        }
        // Gemini 2.5 Auto default (up to 8,192), Gemini 3.5/3.6/3.7/3.8 Flash,
        // Gemini 4 Carbon & Argon default thinking_level = MEDIUM.
        return 8_192;
    }
    if vendor == anthropic::PROVIDER_NAME || lower.starts_with("claude-") {
        // Extended thinking is off unless requested on Claude.
        return 0;
    }
    4_096
}

fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3000}'..='\u{303F}'
            | '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FF00}'..='\u{FFEF}'
    )
}

#[cfg(test)]
mod tests {
    use rig_core::catalog::Catalog;

    use super::*;

    fn spec(vendor: &str, id: &str) -> ModelSpec {
        let provider = ProviderId::catalog(vendor)
            .or_else(|| ProviderId::declare(vendor).ok())
            .expect("provider id");
        Catalog::builtin()
            .get(provider, id)
            .map(|found| {
                let mut s = found.spec.clone();
                s.id = id.to_owned();
                s
            })
            .unwrap_or_else(|| {
                let mut s = ModelSpec::new(provider, id);
                s.input.image = true;
                s
            })
    }

    #[test]
    fn vertex_gemini_4_follows_official_unified_context_and_segment_limits() {
        let policy = AutoBatchPolicy::for_spec(
            &spec("vertexai", "gemini-4-neon"),
            Some("global"),
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(policy.provider_label, "Google Vertex AI (Gemini)");
        assert_eq!(policy.input_token_limit, Some(1_048_576));
        assert_eq!(policy.output_token_limit, Some(65_536));
        assert!(policy.unified_context);
        assert_eq!(policy.max_images_per_request, Some(3_000));
        assert_eq!(policy.max_texts_per_request, 64);
        assert!(policy.enforces_native_schema_cap);
        assert_eq!(policy.image_tokens.estimate(900, 1280), 1_120);
        assert_eq!(policy.thinking_reserve_tokens, 16_384);
        assert_eq!(policy.max_request_bytes, Some(192 * 1024 * 1024));
        assert!(policy.supports_remote_token_count);
    }

    #[test]
    fn vertex_gemini_regional_uses_non_migrated_payload_limit_and_separate_context_for_2_5() {
        let policy = AutoBatchPolicy::for_spec(
            &spec("vertexai", "gemini-2.5-flash"),
            Some("us-central1"),
            Some(Reasoning::Off),
            &GenerationSettings::default(),
        );
        assert!(!policy.unified_context);
        assert_eq!(policy.max_request_bytes, Some(24 * 1024 * 1024));
        assert_eq!(policy.max_images_per_request, Some(3_000));
        assert_eq!(policy.thinking_reserve_tokens, 0);
        assert_eq!(policy.image_tokens.estimate(300, 300), 258);
        assert_eq!(policy.image_tokens.estimate(960, 540), 258 * 6);
    }

    #[test]
    fn gemini_developer_api_detects_vertex_express_route_dynamically() {
        let direct = AutoBatchPolicy::for_spec_with_route(
            &spec("gcp.gemini", "gemini-3.8-flash"),
            None,
            Some(GeminiRouteHint::GenerativeLanguage),
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(direct.provider_label, "Gemini Developer API");
        assert_eq!(direct.max_images_per_request, Some(3_600));
        assert_eq!(direct.max_request_bytes, Some(90 * 1024 * 1024));

        let express = AutoBatchPolicy::for_spec_with_route(
            &spec("gcp.gemini", "gemini-3.8-flash"),
            None,
            Some(GeminiRouteHint::VertexExpress),
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(express.provider_label, "Google Vertex AI (Express)");
        assert_eq!(express.max_images_per_request, Some(3_000));
        assert_eq!(express.max_request_bytes, Some(192 * 1024 * 1024));
    }

    #[test]
    fn openrouter_detects_underlying_provider_family_rules() {
        let claude = AutoBatchPolicy::for_spec(
            &spec("openrouter", "anthropic/claude-sonnet-4-6"),
            None,
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(claude.provider_label, "OpenRouter (Anthropic)");
        assert_eq!(claude.image_tokens, ImageTokenModel::AnthropicVision);
        assert_eq!(claude.chars_per_latin_token, 3.5);
        assert_eq!(claude.max_images_per_request, Some(100));
        assert_eq!(claude.max_inline_image_bytes, Some(5 * 1024 * 1024));

        let gemini = AutoBatchPolicy::for_spec(
            &spec("openrouter", "google/gemini-2.5-flash"),
            None,
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(gemini.provider_label, "OpenRouter (Google Gemini)");
        assert!(!gemini.unified_context);
        assert_eq!(gemini.image_tokens, ImageTokenModel::Gemini25Tiled);
        assert_eq!(gemini.max_images_per_request, Some(3_000));

        let openai = AutoBatchPolicy::for_spec(
            &spec("openrouter", "openai/gpt-5"),
            None,
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(openai.provider_label, "OpenRouter (OpenAI)");
        assert_eq!(openai.image_tokens, ImageTokenModel::OpenAiHighDetail);
        assert_eq!(openai.max_images_per_request, Some(500));
    }

    #[test]
    fn vertex_claude_and_anthropic_direct_follow_their_respective_docs() {
        let vertex_claude = AutoBatchPolicy::for_spec(
            &spec("vertexai", "claude-sonnet-4-6@default"),
            Some("us-east5"),
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(vertex_claude.provider_label, "Google Vertex AI (Claude)");
        assert_eq!(vertex_claude.max_images_per_request, Some(100));
        assert_eq!(vertex_claude.max_inline_image_bytes, Some(5 * 1024 * 1024));
        assert_eq!(vertex_claude.max_request_bytes, Some(28 * 1024 * 1024));
        assert_eq!(vertex_claude.max_texts_per_request, DEFAULT_AUTO_MAX_TEXTS);
        assert!(vertex_claude.supports_remote_token_count);

        let direct_claude = AutoBatchPolicy::for_spec(
            &spec("anthropic", "claude-sonnet-4-6"),
            None,
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(direct_claude.provider_label, "Anthropic Messages API");
        assert_eq!(direct_claude.max_images_per_request, Some(100));
        assert_eq!(direct_claude.max_inline_image_bytes, Some(5 * 1024 * 1024));
        assert_eq!(direct_claude.max_request_bytes, Some(28 * 1024 * 1024));
        assert!(direct_claude.supports_remote_token_count);
    }

    #[test]
    fn groq_streaming_window_respects_official_5_image_limit() {
        let groq = AutoBatchPolicy::for_spec(
            &spec("groq", "meta-llama/llama-4-scout-17b-16e-instruct"),
            None,
            None,
            &GenerationSettings::default(),
        );
        assert_eq!(groq.stream_page_target(true), 5);
    }

    #[test]
    fn cjk_token_estimator_does_not_undercount_japanese() {
        let policy = AutoBatchPolicy::for_spec(
            &spec("vertexai", "gemini-3.8-flash"),
            None,
            None,
            &GenerationSettings::default(),
        );
        // 100 Japanese chars ≈ 150 tokens (whereas naive chars/4 would yield only 25).
        let jp = "あ".repeat(100);
        assert_eq!(policy.estimate_text_tokens(&jp), 150);
    }
}

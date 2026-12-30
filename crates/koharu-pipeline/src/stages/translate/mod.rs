//! Translation: a turn per page in page order, after a history of the
//! project's earlier pages as they are now, so a fix the user made to a name is
//! what the model reads next, and closing the project loses nothing. A page is
//! its texts as a JSON object numbered in reading order, and its answer must
//! keep the keys, held to a schema; an answer echoing the page before's is
//! asked again without the history it copied. A text given back unchanged, such
//! as a copyright line or a "!?", is in the target's script already, so it
//! keeps its own lettering.

mod conversation;
mod model;
mod placement;
mod turn;

use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::Ordering,
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};
use base64::Engine as _;
use icu_experimental::displaynames::{
    DisplayNamesOptions, DisplayNamesPreferences,
    multi::{LanguageDisplayNames, LocaleDisplayNamesFormatter},
};
use icu_locale::LocaleExpander;
use icu_locale_core::{LanguageIdentifier, Locale, langid, subtags::language};
use koharu_llm::{
    AutoBatchPolicy, DEFAULT_AUTO_MAX_TEXTS, GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES,
    GenerationSettings, SafetyFilter, TokenCountRequest, VertexBatchItem, VertexBatchItemOutcome,
    VertexBatchOptions, VertexBatchRunResult,
    rig::{
        completion::{Message, Reasoning},
        driver::DynModel,
        operation::Completion,
    },
};
use koharu_scene::{Block, LayerId, Op, PageId, Project};
use rig_memory::estimate_message_tokens;
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use serde_json::{Value, json};
use tokio::sync::OwnedMutexGuard;
use tracing::{Instrument as _, Span, info_span};

pub(crate) use self::conversation::{Conversation, Conversations, MAX_PARALLEL_TRANSLATE};
use self::{conversation::Exchange, turn::Turn};
use super::{Failed, Member, Stopped, Task, action, amortize, key, writable};
use crate::{Event, PipelineConfig, Stage, TokenUsage, event::now_ms};

/// How pages are grouped into real-time LLM translation requests when an
/// official asynchronous Batch API is not active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, specta::Type)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Batching {
    /// One page per request (default).
    #[default]
    Single,
    /// Dynamically detects the active provider and sizes batches strictly
    /// from its official limits and live token-counting API, halving on overflow.
    Auto,
    /// All ready pages together, halving on overflow or cut-off down to one page.
    Halving,
    /// All ready pages in one request, recursively halving on failure down to one page.
    All,
    /// Fixed number of pages per request.
    Custom { pages: u32 },
}

/// Fallback rolling chunk size when streaming `Batching::Auto` while earlier
/// pages are still being detected / OCR'd and no provider policy is available.
pub(crate) const AUTO_STREAM_PAGES: usize = 6;

impl Batching {
    pub(crate) fn limit(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Custom { pages } => pages.max(1) as usize,
            Self::Auto | Self::Halving | Self::All => usize::MAX,
        }
    }

    /// How many consecutive ready pages to accumulate before launching a
    /// translation batch while `Detect`/`Recognize` are still running.
    pub(crate) fn stream_target(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Auto => AUTO_STREAM_PAGES,
            Self::Custom { pages } => pages.max(1) as usize,
            Self::Halving | Self::All => usize::MAX,
        }
    }

    pub(crate) fn halves(self) -> bool {
        matches!(self, Self::Auto | Self::Halving | Self::All)
    }
}

/// Fallback cap on text entries per `Auto` request when no provider policy is available.
pub(crate) const AUTO_MAX_TEXTS: usize = DEFAULT_AUTO_MAX_TEXTS;

/// Returns the provider-specific text dispatch threshold for `Batching::Auto`
/// while OCR is still streaming pages.
pub(crate) fn auto_stream_max_texts(config: &TranslatorConfig) -> usize {
    koharu_llm::auto_batch_policy_for_reference(&config.model, config.reasoning, &config.generation)
        .map_or(AUTO_MAX_TEXTS, |policy| policy.max_texts_per_request)
}

/// Returns the provider-specific rolling page target for `Batching::Auto`
/// while OCR is still streaming pages (respecting tight provider image caps
/// such as Groq's 5-image limit).
pub(crate) fn auto_stream_pages(config: &TranslatorConfig) -> usize {
    koharu_llm::auto_batch_policy_for_reference(&config.model, config.reasoning, &config.generation)
        .map_or(AUTO_STREAM_PAGES, |policy| {
            policy.stream_page_target(config.vision)
        })
}

fn default_use_batch_api() -> bool {
    true
}

/// Built-in system prompt for translating a single page (`{target}` is replaced with the language name).
pub const DEFAULT_SYSTEM_PROMPT: &str = "Translate the manga text in each message into {target}. Each message is a page's texts as a JSON object, numbered in reading order: translate only the values, and never alter the structure or the keys. Output only the translated JSON, without any explanation.";

/// Built-in system prompt for translating a multi-page batch (`{target}` is replaced with the language name).
pub const DEFAULT_BATCH_SYSTEM_PROMPT: &str = "Translate the manga text in each message into {target}. The message holds multiple consecutive pages as one JSON object whose keys are formatted pXX_YY (page number and text number in reading order): translate only the values, and never alter the structure or the keys. Output only the translated JSON, without any explanation.";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[derive(specta::Type)]
pub struct TranslatorConfig {
    /// A `vendor/model` reference, as koharu-llm connects one.
    pub model: String,
    /// A language CLDR names in English.
    #[serde(deserialize_with = "target")]
    #[specta(type = String)]
    pub target: LanguageIdentifier,
    /// Whether each page's turn shows the model the page itself beside its
    /// texts, as an image goes with a chat message to OpenAI's and Gemini's
    /// models; a model that reads no images goes without it.
    pub vision: bool,
    /// How much the model reasons before it answers: off, or one of rig's
    /// portable levels after OpenAI's `reasoning_effort`, written as one word;
    /// the model's own default when unset. rig refuses off for a model that
    /// can't stop reasoning.
    #[serde(with = "koharu_llm::reasoning")]
    #[specta(type = Option<String>)]
    pub reasoning: Option<Reasoning>,
    /// Optional sampling / token-limit overrides.
    pub generation: GenerationSettings,
    /// Adjustable provider safety filter level (for Gemini and Vertex AI).
    pub safety_filter: SafetyFilter,
    /// Use the selected model/provider's official asynchronous Batch API when
    /// supported (Vertex AI Batch Prediction, Gemini Batch API, Anthropic
    /// Message Batches, OpenAI Batch API, OpenRouter Batch API, Groq/Mistral/xAI).
    /// When unsupported, automatically falls back to `batching`.
    #[serde(default = "default_use_batch_api")]
    pub use_batch_api: bool,
    /// How ready pages are grouped into real-time translation requests when an
    /// official asynchronous Batch API is not active.
    pub batching: Batching,
}

impl TranslatorConfig {
    /// Synchronous estimate of whether this config will dispatch through an
    /// official asynchronous Batch API (used by the scheduler to coalesce all
    /// pages into one batch job before dispatch).
    #[must_use]
    pub(crate) fn uses_official_batch_api_sync(&self) -> bool {
        if !self.use_batch_api {
            return false;
        }
        // OpenRouter's Batch API rejects inline base64 / data-URI images, so
        // vision translation must route through real-time chat completions.
        if self.vision && self.model.starts_with("openrouter/") {
            return false;
        }
        koharu_llm::batch_api_capability_sync(&self.model).supported
    }
}

fn initial_non_auto_chunks(batching: Batching, len: usize) -> VecDeque<Vec<usize>> {
    if len == 0 {
        return VecDeque::new();
    }
    match batching {
        Batching::Single => (0..len).map(|i| vec![i]).collect(),
        Batching::Custom { pages } => {
            let step = pages.max(1) as usize;
            (0..len)
                .collect::<Vec<_>>()
                .chunks(step)
                .map(|c| c.to_vec())
                .collect()
        }
        Batching::Auto | Batching::Halving | Batching::All => VecDeque::from([(0..len).collect()]),
    }
}

impl Default for TranslatorConfig {
    fn default() -> Self {
        Self {
            // On 16 Blue Archive pages 9B read names and meaning that 2B
            // missed, such as Shale for シャーレ where 2B wrote "tray", at
            // about twice the decoding time.
            model: "koharu/index-translate-9b".to_owned(),
            target: langid!("en"),
            vision: false,
            reasoning: None,
            generation: GenerationSettings::default(),
            safety_filter: SafetyFilter::Default,
            use_batch_api: true,
            batching: Batching::Single,
        }
    }
}

/// The built-in single-page system prompt with `{target}` interpolated.
fn system(config: &TranslatorConfig) -> Result<String> {
    Ok(DEFAULT_SYSTEM_PROMPT.replace("{target}", &name(&config.target)?))
}

/// The built-in multi-page batch system prompt with `{target}` interpolated.
fn batch_system(config: &TranslatorConfig) -> Result<String> {
    Ok(DEFAULT_BATCH_SYSTEM_PROMPT.replace("{target}", &name(&config.target)?))
}

fn target<'de, D: Deserializer<'de>>(deserializer: D) -> Result<LanguageIdentifier, D::Error> {
    let target = LanguageIdentifier::deserialize(deserializer)?;
    name(&target).map_err(D::Error::custom)?;
    Ok(target)
}

/// A thumbnail of a page encoded as base64 JPEG alongside its resized pixel
/// dimensions (needed for exact provider image-token calculations).
struct PageImage {
    base64: String,
    width: u32,
    height: u32,
}

/// A page's texts, the page as a JPEG in base 64 when the model sees it, and
/// the pages before it.
struct Page {
    /// Each block and its source's language.
    blocks: Vec<(LayerId, LanguageIdentifier)>,
    texts: Vec<String>,
    image: Option<PageImage>,
    history: Vec<Exchange>,
}

pub(crate) async fn translate(
    task: &Task,
    config: &PipelineConfig,
    mut conversation: OwnedMutexGuard<Conversation>,
) -> Result<()> {
    let translator = config.translator.clone();
    let members = task.members.clone();
    let (vision, target) = (translator.vision, translator.target.clone());
    let (loaded, skipped): (Vec<(Member, Page)>, Vec<Member>) =
        tokio::task::spawn_blocking(move || -> Result<_> {
            let _qos = koharu_runtime::enter_utility_qos();
            let mut out = Vec::with_capacity(members.len());
            let mut skipped = Vec::new();
            for member in members {
                let _span = info_span!("read", stage = %Stage::Translate, page = member.index + 1)
                    .entered();
                match page(&member, vision, &target)? {
                    Some(page) => out.push((member, page)),
                    None => skipped.push(member),
                }
            }
            Ok((out, skipped))
        })
        .await??;
    for member in &skipped {
        member.metrics.set_elapsed_ms(0);
        member.metrics.set_skipped(true);
        task.complete_member(member, None);
    }
    if loaded.is_empty() {
        return Ok(());
    }
    let single_sys = system(&translator)?;
    let skip_batch_for_openrouter_vision = translator.vision
        && translator.model.starts_with("openrouter/")
        && loaded.iter().any(|(_, page)| page.image.is_some());
    if translator.use_batch_api && !skip_batch_for_openrouter_vision {
        let capability = koharu_llm::batch_api_capability(&translator.model).await;
        if capability.supported {
            match translate_provider_batch(
                task,
                &loaded,
                &translator,
                &single_sys,
                capability
                    .api_name
                    .as_deref()
                    .unwrap_or("Official Batch API"),
            )
            .await
            {
                Ok(()) => return Ok(()),
                Err(error) if error.is::<koharu_llm::BatchApiUnavailable>() => {
                    tracing::warn!(
                        model = %translator.model,
                        reason = %error,
                        batching = ?translator.batching,
                        "official Batch API unavailable for this model/account; falling back to real-time translation"
                    );
                }
                Err(error) => return Err(error),
            }
        }
    } else if skip_batch_for_openrouter_vision && translator.use_batch_api {
        tracing::info!(
            model = %translator.model,
            "skipping OpenRouter Batch API because vision mode sends inline base64 page images; using real-time translation"
        );
    }
    let conversation = &mut *conversation;
    let model = match key(Stage::Translate, config) {
        // A local model loads on the GPU thread, which only hands it over:
        // its engine runs on a thread of its own, so the turn waits off the
        // GPU thread while still counting toward the global `AHEAD` cap
        // (matching upstream koharu-rs/koharu).
        Some(key) => {
            let (reference, images) = (translator.model.clone(), translator.vision);
            let first_ref = [&loaded[0].0];
            task.inference(&first_ref, move |models| {
                let model = models.get(&key, |_| model::load(&reference, images))?;
                Ok(DynModel::clone(model))
            })
            .await?
        }
        None => conversation.hosted(&translator).await?,
    };
    let to_tokens = |usage: koharu_llm::rig::completion::Usage| -> Option<TokenUsage> {
        let out = TokenUsage {
            input: usage.input_tokens.unwrap_or(0),
            output: usage.output_tokens.unwrap_or(0),
            cached: usage.cached_input_tokens.unwrap_or(0),
        };
        (!out.is_empty()).then_some(out)
    };
    if loaded.len() == 1 {
        let (member, page) = loaded.into_iter().next().expect("one page");
        let batch_id = Task::next_batch_id();
        let batch_refs = [&member];
        let batch_started = Instant::now();
        task.emit_batch_started(batch_id, &batch_refs, &translator.model);
        task.started(&batch_refs);
        let turn = Turn::new(
            single_sys,
            target_lang(&translator.target),
            &page.texts,
            page.image.as_ref().map(|img| img.base64.as_str()),
            translator.reasoning,
            translator.generation.clone(),
            translator.safety_filter,
        );
        let inf_started = Instant::now();
        let answer = take_turn(
            task,
            batch_id,
            &batch_refs,
            turn,
            conversation,
            &page.history,
            &model,
            info_span!("llm", texts = page.texts.len()),
        );
        let result = tokio::select! {
            answer = answer => answer,
            () = member.cancel.cancelled() => Err(Stopped.into()),
        };
        let (translations, usage) = match result {
            Ok(done) => done,
            Err(error) => {
                if !error.is::<Failed>() && !error.is::<Stopped>() {
                    conversation.reset_hosted();
                }
                let elapsed_ms = batch_started.elapsed().as_millis() as u64;
                member.metrics.set_elapsed_ms(elapsed_ms);
                let queue_wait_ms = member.metrics.queue_wait_ms.load(Ordering::Relaxed);
                task.emit_batch_finished(
                    batch_id,
                    &batch_refs,
                    elapsed_ms,
                    queue_wait_ms,
                    None,
                    false,
                );
                return Err(error);
            }
        };
        member
            .metrics
            .add_inference_ms(inf_started.elapsed().as_millis() as u64);
        let tokens = to_tokens(usage);
        if let Some(t) = tokens {
            member.metrics.set_tokens(t);
        }
        commit_page(&member, &page.blocks, translations, &translator).await?;
        let elapsed_ms = batch_started.elapsed().as_millis() as u64;
        member.metrics.set_elapsed_ms(elapsed_ms);
        let queue_wait_ms = member.metrics.queue_wait_ms.load(Ordering::Relaxed);
        task.emit_batch_finished(
            batch_id,
            &batch_refs,
            elapsed_ms,
            queue_wait_ms,
            tokens,
            false,
        );
        task.complete_member(&member, None);
        return Ok(());
    }

    let batch_sys = batch_system(&translator)?;
    let cancel = loaded[0].0.cancel.clone();
    let mut queue: VecDeque<Vec<usize>> = match translator.batching {
        Batching::Auto => {
            let packed = auto_chunks(
                &loaded,
                &model,
                conversation,
                &translator,
                &single_sys,
                &batch_sys,
            );
            tokio::select! {
                chunks = packed => chunks,
                () = cancel.cancelled() => return Err(Stopped.into()),
            }
        }
        other => initial_non_auto_chunks(other, loaded.len()),
    };

    while let Some(mut chunk) = queue.pop_front() {
        if cancel.is_cancelled() {
            return Err(Stopped.into());
        }
        let first_member = loaded[chunk[0]].0.clone();
        let target = translator.target.clone();
        let history = tokio::task::spawn_blocking(move || {
            let project = first_member.session.lock().project();
            conversation::history(&project, first_member.page, &target)
        })
        .await?;

        let chunk_members: Vec<&Member> = chunk.iter().map(|&idx| &loaded[idx].0).collect();
        let batch_id = Task::next_batch_id();
        let batch_started = Instant::now();
        task.emit_batch_started(batch_id, &chunk_members, &translator.model);
        task.started(&chunk_members);

        if chunk.len() == 1 {
            let (member, page) = &loaded[chunk[0]];
            let turn = Turn::new(
                single_sys.clone(),
                target_lang(&translator.target),
                &page.texts,
                page.image.as_ref().map(|img| img.base64.as_str()),
                translator.reasoning,
                translator.generation.clone(),
                translator.safety_filter,
            );
            let inf_started = Instant::now();
            let answer = take_turn(
                task,
                batch_id,
                &chunk_members,
                turn,
                conversation,
                &history,
                &model,
                info_span!("llm", texts = page.texts.len()),
            );
            let result = tokio::select! {
                answer = answer => answer,
                () = member.cancel.cancelled() => {
                    let elapsed_ms = batch_started.elapsed().as_millis() as u64;
                    member.metrics.set_elapsed_ms(elapsed_ms);
                    task.emit_batch_finished(
                        batch_id,
                        &chunk_members,
                        elapsed_ms,
                        member.metrics.queue_wait_ms.load(Ordering::Relaxed),
                        None,
                        false,
                    );
                    return Err(Stopped.into());
                }
            };
            let inf_ms = inf_started.elapsed().as_millis() as u64;
            member.metrics.set_inference_ms(inf_ms);
            match result {
                Ok((translations, usage)) => {
                    let tokens = to_tokens(usage);
                    if let Some(t) = tokens {
                        member.metrics.set_tokens(t);
                    }
                    commit_page(member, &page.blocks, translations, &translator).await?;
                    let elapsed_ms = batch_started.elapsed().as_millis() as u64;
                    member.metrics.set_elapsed_ms(elapsed_ms);
                    task.emit_batch_finished(
                        batch_id,
                        &chunk_members,
                        elapsed_ms,
                        member.metrics.queue_wait_ms.load(Ordering::Relaxed),
                        tokens,
                        false,
                    );
                    task.complete_member(member, None);
                }
                Err(error) if error.is::<Failed>() => {
                    let elapsed_ms = batch_started.elapsed().as_millis() as u64;
                    member.metrics.set_elapsed_ms(elapsed_ms);
                    task.emit_batch_finished(
                        batch_id,
                        &chunk_members,
                        elapsed_ms,
                        member.metrics.queue_wait_ms.load(Ordering::Relaxed),
                        None,
                        false,
                    );
                    task.complete_member(
                        member,
                        Some(format!("{} failed: {error:#}", Stage::Translate)),
                    );
                }
                Err(error) => {
                    conversation.reset_hosted();
                    let elapsed_ms = batch_started.elapsed().as_millis() as u64;
                    member.metrics.set_elapsed_ms(elapsed_ms);
                    task.emit_batch_finished(
                        batch_id,
                        &chunk_members,
                        elapsed_ms,
                        member.metrics.queue_wait_ms.load(Ordering::Relaxed),
                        None,
                        false,
                    );
                    return Err(error);
                }
            }
            continue;
        }

        let batch_inputs: Vec<(&[String], Option<&str>)> = chunk
            .iter()
            .map(|&idx| {
                let page = &loaded[idx].1;
                (
                    page.texts.as_slice(),
                    page.image.as_ref().map(|img| img.base64.as_str()),
                )
            })
            .collect();
        let total_texts: usize = batch_inputs.iter().map(|(texts, _)| texts.len()).sum();
        let turn = Turn::new_batch(
            batch_sys.clone(),
            target_lang(&translator.target),
            &batch_inputs,
            translator.reasoning,
            translator.generation.clone(),
            translator.safety_filter,
        );
        let inf_started = Instant::now();
        let answer = take_turn(
            task,
            batch_id,
            &chunk_members,
            turn,
            conversation,
            &history,
            &model,
            info_span!("llm", pages = chunk.len(), texts = total_texts),
        );
        let result = tokio::select! {
            answer = answer => answer,
            () = cancel.cancelled() => {
                let batch_elapsed_ms = batch_started.elapsed().as_millis() as u64;
                let queue_wait_ms = loaded[chunk[0]]
                    .0
                    .metrics
                    .queue_wait_ms
                    .load(Ordering::Relaxed);
                task.emit_batch_finished(
                    batch_id,
                    &chunk_members,
                    batch_elapsed_ms,
                    queue_wait_ms,
                    None,
                    false,
                );
                return Err(Stopped.into());
            }
        };
        let inf_ms = inf_started.elapsed().as_millis() as u64;
        let queue_wait_ms = loaded[chunk[0]]
            .0
            .metrics
            .queue_wait_ms
            .load(Ordering::Relaxed);
        match result {
            Ok((all_translations, usage)) => {
                let tokens = to_tokens(usage);
                let mut iter = all_translations.into_iter();
                let denom = total_texts.max(1) as u64;
                for &idx in &chunk {
                    let (member, page) = &loaded[idx];
                    if let Some(t) = tokens {
                        let weight = page.texts.len() as u64;
                        member.metrics.set_tokens(TokenUsage {
                            input: (t.input * weight) / denom,
                            output: (t.output * weight) / denom,
                            cached: (t.cached * weight) / denom,
                        });
                    }
                    let translations: Vec<String> = iter.by_ref().take(page.texts.len()).collect();
                    commit_page(member, &page.blocks, translations, &translator).await?;
                }
                let batch_elapsed_ms = batch_started.elapsed().as_millis() as u64;
                let chunk_len = chunk.len();
                for (pos, &idx) in chunk.iter().enumerate() {
                    let metrics = &loaded[idx].0.metrics;
                    metrics.set_elapsed_ms(amortize(batch_elapsed_ms, chunk_len, pos));
                    metrics.set_inference_ms(amortize(inf_ms, chunk_len, pos));
                }
                task.emit_batch_finished(
                    batch_id,
                    &chunk_members,
                    batch_elapsed_ms,
                    queue_wait_ms,
                    tokens,
                    false,
                );
                for &idx in &chunk {
                    task.complete_member(&loaded[idx].0, None);
                }
            }
            Err(error) if translator.batching.halves() && turn::is_batch_splittable(&error) => {
                task.emit_batch_finished(
                    batch_id,
                    &chunk_members,
                    batch_started.elapsed().as_millis() as u64,
                    queue_wait_ms,
                    None,
                    true,
                );
                let mid = chunk.len() / 2;
                let right = chunk.split_off(mid);
                tracing::info!(
                    left = chunk.len(),
                    right = right.len(),
                    error = %error,
                    "batch translation failed; splitting in half"
                );
                queue.push_front(right);
                queue.push_front(chunk);
            }
            Err(error) if error.is::<Failed>() => {
                let batch_elapsed_ms = batch_started.elapsed().as_millis() as u64;
                let chunk_len = chunk.len();
                task.emit_batch_finished(
                    batch_id,
                    &chunk_members,
                    batch_elapsed_ms,
                    queue_wait_ms,
                    None,
                    false,
                );
                let reason = format!("{} failed: {error:#}", Stage::Translate);
                for (pos, &idx) in chunk.iter().enumerate() {
                    let member = &loaded[idx].0;
                    member
                        .metrics
                        .set_elapsed_ms(amortize(batch_elapsed_ms, chunk_len, pos));
                    task.complete_member(member, Some(reason.clone()));
                }
            }
            Err(error) => {
                conversation.reset_hosted();
                let batch_elapsed_ms = batch_started.elapsed().as_millis() as u64;
                let chunk_len = chunk.len();
                for (pos, &idx) in chunk.iter().enumerate() {
                    loaded[idx].0.metrics.set_elapsed_ms(amortize(
                        batch_elapsed_ms,
                        chunk_len,
                        pos,
                    ));
                }
                task.emit_batch_finished(
                    batch_id,
                    &chunk_members,
                    batch_elapsed_ms,
                    queue_wait_ms,
                    None,
                    false,
                );
                return Err(error);
            }
        }
    }

    Ok(())
}

/// Executes a translation turn while forwarding hosted HTTP / stream retry
/// notices (such as HTTP 429 rate-limit backoffs) as [`Event::StageRetrying`].
#[allow(clippy::too_many_arguments)]
async fn take_turn(
    task: &Task,
    batch_id: u64,
    members: &[&Member],
    turn: Turn<'_>,
    conversation: &mut Conversation,
    history: &[Exchange],
    model: &DynModel<Completion>,
    span: Span,
) -> Result<(Vec<String>, koharu_llm::rig::completion::Usage)> {
    let run = members[0].run;
    let stage = task.stage;
    let events = task.events.clone();
    let pages: Vec<PageId> = members.iter().map(|m| m.page).collect();
    koharu_llm::with_retry_observer(
        move |notice| {
            let wait_ms = notice.wait.as_millis().min(u64::MAX as u128) as u64;
            events.send(Event::StageRetrying {
                run,
                stage,
                batch_id: Some(batch_id),
                pages: pages.clone(),
                attempt: notice.attempt,
                status: notice.status,
                retry_at_ms: now_ms().saturating_add(wait_ms),
                wait_ms,
                reason: notice.reason,
            });
        },
        turn.take(conversation, history, model).instrument(span),
    )
    .await
}

/// Runs an asynchronous official provider Batch API job (Vertex AI Batch
/// Prediction, Gemini Batch API, Anthropic Message Batches, OpenAI Batch API,
/// OpenRouter Batch API, Groq/Mistral/xAI Batch API) for all pages in `loaded`,
/// committing each succeeded page as its own undo step while isolating per-row
/// errors.
async fn translate_provider_batch(
    task: &Task,
    loaded: &[(Member, Page)],
    translator: &TranslatorConfig,
    single_sys: &str,
    api_label: &str,
) -> Result<()> {
    let policy = koharu_llm::auto_batch_policy_for_reference_async(
        &translator.model,
        translator.reasoning,
        &translator.generation,
    )
    .await;
    let supports_image = policy.as_ref().is_none_or(|p| p.supports_image);
    let page_width = loaded.len().max(1).to_string().len().max(4);
    let items: Vec<VertexBatchItem> = loaded
        .iter()
        .enumerate()
        .map(|(idx, (_, page))| {
            let keys = turn::batch_item_keys(idx + 1, page_width, page.texts.len());
            let prompt = turn::numbered(&keys, &page.texts);
            let response_schema = (keys.len() <= GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES)
                .then(|| turn::schema_value(&keys));
            let image_base64 = supports_image
                .then(|| page.image.as_ref().map(|img| img.base64.clone()))
                .flatten();
            VertexBatchItem {
                id: format!("page-{idx}"),
                keys,
                system: single_sys.to_owned(),
                prompt,
                image_base64,
                response_schema,
            }
        })
        .collect();

    let batch_members: Vec<&Member> = loaded.iter().map(|(m, _)| m).collect();
    let batch_id = Task::next_batch_id();
    let batch_started = Instant::now();
    let queue_wait_ms = loaded[0].0.metrics.queue_wait_ms.load(Ordering::Relaxed);
    task.emit_batch_started(batch_id, &batch_members, &translator.model);
    task.started(&batch_members);

    let run_id = loaded[0].0.run;
    let stage = task.stage;
    let events = task.events.clone();
    let page_ids: Vec<PageId> = batch_members.iter().map(|m| m.page).collect();
    let cancel = loaded[0].0.cancel.clone();
    let options = VertexBatchOptions {
        model_reference: translator.model.clone(),
        reasoning: translator.reasoning,
        generation: translator.generation.clone(),
        safety_filter: translator.safety_filter,
        max_output_tokens: policy.as_ref().and_then(|p| p.output_token_limit),
    };

    let inf_started = Instant::now();
    let mut poll_attempt: u32 = 0;
    let api_label = api_label.to_owned();
    let batch_result = koharu_llm::run_provider_batch(
        &options,
        &items,
        move |progress| {
            poll_attempt = poll_attempt.saturating_add(1);
            let wait_ms = progress.poll_wait.as_millis().min(u64::MAX as u128) as u64;
            let reason = format!(
                "{api_label} ({}) — {}/{} done",
                progress.state, progress.completed, progress.total
            );
            events.send(Event::StageRetrying {
                run: run_id,
                stage,
                batch_id: Some(batch_id),
                pages: page_ids.clone(),
                attempt: poll_attempt,
                status: None,
                retry_at_ms: now_ms().saturating_add(wait_ms),
                wait_ms,
                reason,
            });
        },
        cancel.cancelled(),
    )
    .await;
    let inf_ms = inf_started.elapsed().as_millis() as u64;
    let batch_elapsed_ms = batch_started.elapsed().as_millis() as u64;

    match batch_result {
        Ok(VertexBatchRunResult::Cancelled { .. }) => {
            task.emit_batch_finished(
                batch_id,
                &batch_members,
                batch_elapsed_ms,
                queue_wait_ms,
                None,
                false,
            );
            Err(Stopped.into())
        }
        Err(error) => {
            let is_fallback = error.is::<koharu_llm::BatchApiUnavailable>();
            if !is_fallback {
                for (pos, (member, _)) in loaded.iter().enumerate() {
                    member
                        .metrics
                        .set_elapsed_ms(amortize(batch_elapsed_ms, loaded.len(), pos));
                }
            }
            task.emit_batch_finished(
                batch_id,
                &batch_members,
                batch_elapsed_ms,
                queue_wait_ms,
                None,
                is_fallback,
            );
            Err(error)
        }
        Ok(VertexBatchRunResult::Completed { outcomes, .. }) => {
            let mut total_tokens = TokenUsage::default();
            for (pos, ((member, page), (item, outcome))) in
                loaded.iter().zip(items.iter().zip(outcomes)).enumerate()
            {
                member
                    .metrics
                    .set_elapsed_ms(amortize(batch_elapsed_ms, loaded.len(), pos));
                member
                    .metrics
                    .set_inference_ms(amortize(inf_ms, loaded.len(), pos));
                match outcome {
                    VertexBatchItemOutcome::Ok { text, usage } => {
                        let page_tokens = TokenUsage {
                            input: usage.input_tokens.unwrap_or(0),
                            output: usage.output_tokens.unwrap_or(0),
                            cached: usage.cached_input_tokens.unwrap_or(0),
                        };
                        if !page_tokens.is_empty() {
                            member.metrics.set_tokens(page_tokens);
                            total_tokens.add(page_tokens);
                        }
                        match turn::parse_and_sanitize(&text, &item.keys, &page.texts) {
                            Ok(translations) => {
                                commit_page(member, &page.blocks, translations, translator).await?;
                                task.complete_member(member, None);
                            }
                            Err(err) => {
                                task.complete_member(
                                    member,
                                    Some(format!("{} failed: {err:#}", Stage::Translate)),
                                );
                            }
                        }
                    }
                    VertexBatchItemOutcome::Failed(reason) => {
                        task.complete_member(
                            member,
                            Some(format!("{} failed: {reason}", Stage::Translate)),
                        );
                    }
                }
            }
            task.emit_batch_finished(
                batch_id,
                &batch_members,
                batch_elapsed_ms,
                queue_wait_ms,
                (!total_tokens.is_empty()).then_some(total_tokens),
                false,
            );
            Ok(())
        }
    }
}

/// Per-page resource cost computed against the active provider's official [`AutoBatchPolicy`].
#[derive(Clone, Copy, Debug)]
struct PageAutoCost {
    local_input_tokens: u64,
    estimated_output_tokens: u64,
    texts: usize,
    images: usize,
    payload_bytes: usize,
}

/// Packs pages for `Batching::Auto` strictly following the active provider's
/// official documentation (context window, unified vs separate input+output,
/// single-turn output & thinking reserve, official image tokens & image count,
/// inline request payload bytes, native structured-output schema bounds,
/// conversation history, and live free provider token counting via `:countTokens`
/// / `count-tokens:rawPredict` / `/v1/messages/count_tokens` /
/// `/v1/responses/input_tokens`).
async fn auto_chunks(
    loaded: &[(Member, Page)],
    model: &DynModel<Completion>,
    conversation: &Conversation,
    translator: &TranslatorConfig,
    single_sys: &str,
    batch_sys: &str,
) -> VecDeque<Vec<usize>> {
    let policy = match model.spec() {
        Some(spec) => Some(
            koharu_llm::auto_batch_policy_async(spec, translator.reasoning, &translator.generation)
                .await,
        ),
        None => {
            koharu_llm::auto_batch_policy_for_reference_async(
                &translator.model,
                translator.reasoning,
                &translator.generation,
            )
            .await
        }
    };
    let Some(policy) = policy else {
        // Completely unknown model without spec: fall back to safe local packing.
        let system_tokens = estimate_message_tokens(&Message::System {
            content: batch_sys.to_owned(),
        });
        let costs: Vec<PageAutoCost> = loaded
            .iter()
            .map(|(_, page)| {
                let keys = turn::keys(page.texts.len());
                let body = turn::numbered(&keys, &page.texts);
                let text_tokens = estimate_message_tokens(&Message::user(&body));
                let image_tokens = if page.image.is_some() { 1_120 } else { 0 };
                let payload_bytes =
                    body.len() + page.image.as_ref().map_or(0, |img| img.base64.len()) + 256;
                PageAutoCost {
                    local_input_tokens: text_tokens + image_tokens,
                    estimated_output_tokens: (page.texts.len() as u64).saturating_mul(32),
                    texts: page.texts.len(),
                    images: usize::from(page.image.is_some()),
                    payload_bytes,
                }
            })
            .collect();
        return pack_chunks_fallback(&costs, system_tokens, AUTO_MAX_TEXTS);
    };

    let page_costs: Vec<PageAutoCost> = loaded
        .iter()
        .map(|(_, page)| page_auto_cost(page, &policy))
        .collect();

    let first_history = loaded
        .first()
        .map(|(_, page)| page.history.as_slice())
        .unwrap_or(&[]);
    let history_window = conversation.window(first_history, 0, model);
    let history_tokens: u64 = history_window
        .iter()
        .map(|ex| {
            ex.texts
                .iter()
                .chain(&ex.translations)
                .map(|s| policy.estimate_text_tokens(s).saturating_add(8))
                .sum::<u64>()
        })
        .sum();
    let history_messages: Vec<Message> = history_window
        .iter()
        .flat_map(|ex| ex.messages.iter().cloned())
        .collect();
    let system_tokens = policy.estimate_text_tokens(batch_sys);

    if !policy.supports_remote_token_count {
        return pack_chunks_with_policy(&page_costs, &policy, system_tokens, history_tokens);
    }

    // Provider supports a free token-counting API (Vertex AI `:countTokens`,
    // Vertex AI Claude `count-tokens:rawPredict`, Gemini Developer API `:countTokens`,
    // Anthropic `/v1/messages/count_tokens`, OpenAI `/v1/responses/input_tokens`).
    // Pack chunk by chunk, measuring each candidate with the live server tokenizer
    // so every batch strictly obeys the provider's exact token limits.
    let mut chunks = VecDeque::new();
    let mut cursor = 0usize;
    let mut remote_available = true;
    while cursor < loaded.len() {
        let mut chunk_end = next_local_chunk_end(
            &page_costs,
            cursor,
            &policy,
            system_tokens,
            history_tokens,
            false,
        );
        if remote_available {
            let chunk_indices: Vec<usize> = (cursor..chunk_end).collect();
            let chunk_output: u64 = chunk_indices
                .iter()
                .map(|&i| page_costs[i].estimated_output_tokens)
                .sum();
            let max_input = policy.max_input_tokens(chunk_output);
            match count_chunk_tokens_remote(
                loaded,
                &chunk_indices,
                model,
                &policy,
                translator,
                single_sys,
                batch_sys,
                &history_messages,
            )
            .await
            {
                Ok(Some(counted)) => {
                    tracing::debug!(
                        model = %translator.model,
                        pages = chunk_indices.len(),
                        counted_tokens = counted,
                        max_input,
                        "measured Auto batch with provider countTokens API"
                    );
                    if let Some(budget) = max_input
                        && counted > budget
                        && chunk_indices.len() > 1
                    {
                        // Binary-search the largest prefix that fits strictly within
                        // the provider's exact token budget.
                        let mut lo = 1usize;
                        let mut hi = chunk_indices.len() - 1;
                        let mut best = 1usize;
                        while lo <= hi {
                            let mid = lo + (hi - lo) / 2;
                            let probe: Vec<usize> = (cursor..cursor + mid).collect();
                            let probe_out: u64 = probe
                                .iter()
                                .map(|&i| page_costs[i].estimated_output_tokens)
                                .sum();
                            let probe_budget = policy.max_input_tokens(probe_out).unwrap_or(budget);
                            match count_chunk_tokens_remote(
                                loaded,
                                &probe,
                                model,
                                &policy,
                                translator,
                                single_sys,
                                batch_sys,
                                &history_messages,
                            )
                            .await
                            {
                                Ok(Some(tokens)) if tokens <= probe_budget => {
                                    best = mid;
                                    lo = mid + 1;
                                }
                                Ok(Some(_)) => {
                                    if mid <= 1 {
                                        break;
                                    }
                                    hi = mid - 1;
                                }
                                _ => {
                                    remote_available = false;
                                    break;
                                }
                            }
                        }
                        chunk_end = cursor + best;
                    } else if let Some(budget) = max_input
                        && counted < budget
                        && chunk_end < loaded.len()
                    {
                        // If local packing stopped only because of our conservative
                        // local input-token estimate (while still under hard image,
                        // schema, output, and payload limits), allow growing up to
                        // the hard limits and verifying with `:countTokens`.
                        let hard_end = next_local_chunk_end(
                            &page_costs,
                            cursor,
                            &policy,
                            system_tokens,
                            history_tokens,
                            true,
                        );
                        if hard_end > chunk_end {
                            let mut lo = chunk_end + 1;
                            let mut hi = hard_end;
                            while lo <= hi {
                                let mid = lo + (hi - lo) / 2;
                                let probe: Vec<usize> = (cursor..mid).collect();
                                let probe_out: u64 = probe
                                    .iter()
                                    .map(|&i| page_costs[i].estimated_output_tokens)
                                    .sum();
                                let probe_budget =
                                    policy.max_input_tokens(probe_out).unwrap_or(budget);
                                match count_chunk_tokens_remote(
                                    loaded,
                                    &probe,
                                    model,
                                    &policy,
                                    translator,
                                    single_sys,
                                    batch_sys,
                                    &history_messages,
                                )
                                .await
                                {
                                    Ok(Some(tokens)) if tokens <= probe_budget => {
                                        chunk_end = mid;
                                        lo = mid + 1;
                                    }
                                    Ok(Some(_)) => {
                                        if mid <= chunk_end + 1 {
                                            break;
                                        }
                                        hi = mid - 1;
                                    }
                                    _ => {
                                        remote_available = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(None) => {
                    remote_available = false;
                }
                Err(error) => {
                    tracing::debug!(
                        model = %translator.model,
                        error = %error,
                        "provider countTokens unavailable; falling back to official local limits"
                    );
                    remote_available = false;
                }
            }
        }
        chunks.push_back((cursor..chunk_end).collect());
        cursor = chunk_end;
    }
    chunks
}

#[allow(clippy::too_many_arguments)]
async fn count_chunk_tokens_remote(
    loaded: &[(Member, Page)],
    chunk: &[usize],
    model: &DynModel<Completion>,
    policy: &AutoBatchPolicy,
    translator: &TranslatorConfig,
    single_sys: &str,
    batch_sys: &str,
    history_messages: &[Message],
) -> Result<Option<u64>> {
    let (system, user, keys) = if chunk.len() == 1 {
        let page = &loaded[chunk[0]].1;
        let turn = Turn::new(
            single_sys.to_owned(),
            target_lang(&translator.target),
            &page.texts,
            page.image.as_ref().map(|img| img.base64.as_str()),
            translator.reasoning,
            translator.generation.clone(),
            translator.safety_filter,
        );
        (
            single_sys,
            turn.message(model),
            turn::keys(page.texts.len()),
        )
    } else {
        let batch_inputs: Vec<(&[String], Option<&str>)> = chunk
            .iter()
            .map(|&idx| {
                let page = &loaded[idx].1;
                (
                    page.texts.as_slice(),
                    page.image.as_ref().map(|img| img.base64.as_str()),
                )
            })
            .collect();
        let counts: Vec<usize> = batch_inputs.iter().map(|(t, _)| t.len()).collect();
        let turn = Turn::new_batch(
            batch_sys.to_owned(),
            target_lang(&translator.target),
            &batch_inputs,
            translator.reasoning,
            translator.generation.clone(),
            translator.safety_filter,
        );
        (batch_sys, turn.message(model), turn::batch_keys(&counts))
    };
    let schema = (policy.enforces_native_schema_cap
        && keys.len() <= GEMINI_MAX_NATIVE_SCHEMA_PROPERTIES)
        .then(|| turn::schema_value(&keys));
    let req = TokenCountRequest {
        system,
        history: history_messages,
        user: &user,
        response_schema: schema.as_ref(),
    };
    koharu_llm::count_tokens(&translator.model, &req).await
}

fn page_auto_cost(page: &Page, policy: &AutoBatchPolicy) -> PageAutoCost {
    let keys = turn::keys(page.texts.len());
    let body = turn::numbered(&keys, &page.texts);
    let text_tokens = policy.estimate_text_tokens(&body).saturating_add(12);
    let (image_tokens, images, image_bytes) = match &page.image {
        Some(img) if policy.supports_image => (
            policy.image_tokens.estimate(img.width, img.height),
            1,
            img.base64.len() + 128,
        ),
        _ => (0, 0, 0),
    };
    PageAutoCost {
        local_input_tokens: text_tokens.saturating_add(image_tokens),
        estimated_output_tokens: policy.estimate_output_tokens(&page.texts),
        texts: page.texts.len(),
        images,
        payload_bytes: body.len().saturating_add(image_bytes).saturating_add(128),
    }
}

/// Computes the exclusive end index of the next chunk starting at `start` under
/// `policy`. When `ignore_local_input_tokens` is `true`, only hard structural
/// limits (texts/schema, image count, payload bytes, output/thinking tokens) are
/// checked so live remote `:countTokens` can determine the exact input-token fit.
fn next_local_chunk_end(
    page_costs: &[PageAutoCost],
    start: usize,
    policy: &AutoBatchPolicy,
    system_tokens: u64,
    history_tokens: u64,
    ignore_local_input_tokens: bool,
) -> usize {
    let mut input_tokens = 0u64;
    let mut output_tokens = 0u64;
    let mut texts = 0usize;
    let mut images = 0usize;
    let mut payload_bytes = 2_048usize; // JSON envelope + system instruction overhead
    let mut count = 0usize;

    for cost in &page_costs[start..] {
        let next_pages = count + 1;
        let next_texts = texts.saturating_add(cost.texts);
        let next_images = images.saturating_add(cost.images);
        let next_bytes = payload_bytes.saturating_add(cost.payload_bytes);
        let next_output = output_tokens.saturating_add(cost.estimated_output_tokens);
        let next_input = input_tokens.saturating_add(cost.local_input_tokens);
        let schema_tokens = if policy.enforces_native_schema_cap {
            policy.estimate_schema_tokens(next_texts)
        } else {
            0
        };
        let total_input = system_tokens
            .saturating_add(history_tokens)
            .saturating_add(schema_tokens)
            .saturating_add(next_input);

        let over_texts = next_texts > policy.max_texts_per_request;
        let over_images = policy
            .max_images_per_request
            .is_some_and(|cap| next_images > cap);
        let over_bytes = policy.max_request_bytes.is_some_and(|cap| next_bytes > cap);
        let over_output = policy
            .visible_output_budget(next_pages)
            .is_some_and(|budget| next_output > budget);
        let over_input = !ignore_local_input_tokens
            && policy
                .max_input_tokens(next_output)
                .is_some_and(|budget| total_input > budget);

        if count > 0 && (over_texts || over_images || over_bytes || over_output || over_input) {
            break;
        }
        count = next_pages;
        texts = next_texts;
        images = next_images;
        payload_bytes = next_bytes;
        output_tokens = next_output;
        input_tokens = next_input;
    }
    start + count.max(1)
}

fn pack_chunks_with_policy(
    page_costs: &[PageAutoCost],
    policy: &AutoBatchPolicy,
    system_tokens: u64,
    history_tokens: u64,
) -> VecDeque<Vec<usize>> {
    let mut chunks = VecDeque::new();
    let mut cursor = 0usize;
    while cursor < page_costs.len() {
        let end = next_local_chunk_end(
            page_costs,
            cursor,
            policy,
            system_tokens,
            history_tokens,
            false,
        );
        chunks.push_back((cursor..end).collect());
        cursor = end;
    }
    chunks
}

fn pack_chunks_fallback(
    page_costs: &[PageAutoCost],
    _system_tokens: u64,
    max_texts: usize,
) -> VecDeque<Vec<usize>> {
    let mut chunks = VecDeque::new();
    let mut current = Vec::new();
    let mut texts = 0usize;
    for (idx, cost) in page_costs.iter().enumerate() {
        if !current.is_empty() && texts + cost.texts > max_texts {
            chunks.push_back(std::mem::take(&mut current));
            texts = 0;
        }
        current.push(idx);
        texts = texts.saturating_add(cost.texts);
    }
    if !current.is_empty() {
        chunks.push_back(current);
    }
    chunks
}

/// Places and writes one page's translations as its own undo step.
async fn commit_page(
    member: &Member,
    blocks: &[(LayerId, LanguageIdentifier)],
    translations: Vec<String>,
    translator: &TranslatorConfig,
) -> Result<()> {
    let translated = blocks
        .iter()
        .cloned()
        .zip(translations)
        .map(|((block, source), text)| Translated {
            block,
            source,
            text,
            placed: None,
        })
        .collect();
    // Placing measures the texts, which waits for a font that isn't in yet,
    // so it's done before the project is held to write them.
    let (read, target) = (member.clone(), translator.target.clone());
    let translated = tokio::task::spawn_blocking(move || {
        let _span = info_span!("place", stage = %Stage::Translate, page = read.index + 1).entered();
        let project = read.session.lock().project();
        placed(&project, read.page, translated, &target)
    })
    .await??;
    let translator = translator.clone();
    member
        .apply(Stage::Translate, move |session| {
            Ok(written(&session.project(), translated, &translator))
        })
        .await
}

/// The page's texts the task works on, the page itself when the model sees
/// it, and the pages before it translated into `target`; `None` when it has
/// no text.
fn page(member: &Member, vision: bool, target: &LanguageIdentifier) -> Result<Option<Page>> {
    // A page with no scan, such as a blank one with typed text, goes
    // without its image.
    let seen = if vision { member.scan()? } else { None };
    let (project, image) = match seen {
        Some((project, scan)) => (project, Some(sight(&scan)?)),
        None => (member.session.lock().project(), None),
    };
    let (blocks, texts): (Vec<_>, Vec<_>) = member
        .blocks(&project)
        .into_iter()
        .map(|(id, block)| {
            let text = block.source.content.text();
            ((id, block.source.language.clone()), text)
        })
        .filter(|(_, text)| !text.trim().is_empty())
        .unzip();
    Ok((!texts.is_empty()).then(|| Page {
        blocks,
        texts,
        image,
        history: conversation::history(&project, member.page, target),
    }))
}

/// The longest side of the page a model sees, in pixels: about 1,120 image
/// tokens to Index-Translate, above the 1,024 llama.cpp asks of Qwen-VL
/// models, where the whole scan took 4,050 and read no better.
const SIGHT: u32 = 1280;

/// `scan` at `SIGHT` as a JPEG in base 64 alongside its resized pixel dimensions.
/// Each pixel averages the scan's under it: a fraction of Lanczos's time, and
/// the page is on the translation's critical path.
fn sight(scan: &image::DynamicImage) -> Result<PageImage> {
    let page = scan.thumbnail(SIGHT, SIGHT).to_rgb8();
    let (width, height) = page.dimensions();
    let mut bytes = Vec::new();
    page.write_to(
        &mut std::io::Cursor::new(&mut bytes),
        image::ImageFormat::Jpeg,
    )?;
    Ok(PageImage {
        base64: base64::engine::general_purpose::STANDARD.encode(bytes),
        width,
        height,
    })
}

/// A block's new translation.
struct Translated {
    block: LayerId,
    /// Its source's language.
    source: LanguageIdentifier,
    text: String,
    /// The patch placing it, unless it isn't written.
    placed: Option<Value>,
}

/// Whether `text` is `block`'s source given back, intentionally corrupted
/// mojibake source text, or garbled mojibake output: its clean-up would erase
/// the lettering for the translation to redraw it in another hand.
fn unchanged(block: &Block, text: &str) -> bool {
    let source = block.source.content.text();
    text.trim() == source.trim()
        || turn::is_corrupted_source(&source)
        || turn::is_mojibake_output(text)
}

/// `translated` placed on `page`, as it is now.
fn placed(
    project: &Project,
    page: PageId,
    mut translated: Vec<Translated>,
    target: &LanguageIdentifier,
) -> Result<Vec<Translated>> {
    let texts: Vec<(LayerId, String)> = translated
        .iter()
        .filter(|each| {
            writable(project, each.block).is_some_and(|block| !unchanged(block, &each.text))
        })
        .map(|each| (each.block, each.text.clone()))
        .collect();
    if texts.is_empty() {
        return Ok(translated);
    }
    let mut patches: HashMap<LayerId, Value> = placement::place(project, page, &texts, target)?
        .into_iter()
        .collect();
    for each in &mut translated {
        each.placed = patches.remove(&each.block);
    }
    Ok(translated)
}

/// The ops writing each block's translation, as it's placed, into the project
/// as it is now.
fn written(project: &Project, translated: Vec<Translated>, config: &TranslatorConfig) -> Vec<Op> {
    let target = &config.target;
    let mut ops = Vec::new();
    for each in translated {
        let block = each.block;
        let Some(found) = writable(project, block) else {
            continue;
        };
        let Some(placed) = each.placed else {
            if unchanged(found, &each.text) {
                ops.push(Op::UpdateLayer {
                    layer: block.into(),
                    patch: json!({"translation": null, "cleanup": {"visible": false}}),
                });
                let parameters = json!({"sourceLanguage": each.source, "targetLanguage": target});
                ops.push(Op::SetAttribute {
                    layer: block.into(),
                    namespace: "c2pa".to_owned(),
                    key: "translation".to_owned(),
                    value: Some(action("c2pa.translated", &config.model, Some(parameters))),
                });
            }
            continue;
        };
        ops.push(Op::SetText {
            layer: block.into(),
            text: each.text,
        });
        ops.push(Op::UpdateLayer {
            layer: block.into(),
            patch: placed,
        });
        ops.push(Op::UpdateLayer {
            layer: block.into(),
            patch: json!({"translation": {"language": target}, "cleanup": {"visible": true}}),
        });
        let parameters = json!({"sourceLanguage": each.source, "targetLanguage": target});
        ops.push(Op::SetAttribute {
            layer: block.into(),
            namespace: "c2pa".to_owned(),
            key: "translation".to_owned(),
            value: Some(action("c2pa.translated", &config.model, Some(parameters))),
        });
    }
    ops
}

/// The target as it's named: Chinese by its script, which its region implies,
/// and another language without a region its language implies, as ja-JP is
/// Japanese.
fn named(target: &LanguageIdentifier) -> LanguageIdentifier {
    let mut target = target.clone();
    let expander = LocaleExpander::new_extended();
    if target.language == language!("zh") {
        expander.maximize(&mut target);
        target.region = None;
    } else {
        expander.minimize(&mut target);
    }
    target
}

/// The target as PLaMo 3 Translate's chat template reads `target_lang`: the
/// language and the script it's [`named`] by, in lower case, such as `zh-hans`.
fn target_lang(target: &LanguageIdentifier) -> String {
    let mut target = named(target);
    target.region = None;
    target.to_string().to_ascii_lowercase()
}

/// The target's plain English name from CLDR, such as Simplified Chinese, as
/// it's [`named`]. A language CLDR doesn't name fails, rather than going in as
/// its tag.
fn name(target: &LanguageIdentifier) -> Result<String> {
    let target = named(target);
    let english = DisplayNamesPreferences::from(&langid!("en"));
    let options = DisplayNamesOptions::default();
    let languages = LanguageDisplayNames::try_new(english, options)
        .context("couldn't load CLDR's language names")?;
    ensure!(
        languages.of(target.language).is_some(),
        "CLDR has no English name for {target}"
    );
    let locales = LocaleDisplayNamesFormatter::try_new(english, options)
        .context("couldn't load CLDR's locale names")?;
    Ok(locales.of(&Locale::from(target)).into_owned())
}

#[cfg(test)]
mod tests {
    use koharu_scene::{Edit, Session};

    use super::*;

    #[test]
    fn a_balloon_locked_while_translating_leaves_the_others_their_translation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut session =
            Session::create(dir.path().join("test.khr"), koharu_scene::Meta::default())?;
        let block = |x: f64| {
            json!({"kind": "block", "source": {
                "content": "猫", "language": "ja",
                "frame": {"box": {"bounds": {"x": x, "y": 20.0, "width": 40.0, "height": 120.0}}},
            }})
        };
        session.apply(Edit {
            label: "test".to_owned(),
            ops: serde_json::from_value(json!([
                {"op": "add_page", "id": "$p", "index": 0, "size": {"width": 400, "height": 400}},
                {"op": "add_layer", "id": "$balloon", "page": "$p", "index": 0,
                    "layer": {"kind": "balloon", "outline": "M0 0 L200 0 L200 160 L0 160 Z"}},
                {"op": "add_layer", "page": "$p", "parent": "$balloon", "index": 0,
                    "layer": block(20.0)},
                {"op": "add_layer", "page": "$p", "index": 1, "layer": block(220.0)},
                // The lock comes on after the translator read the page.
                {"op": "update_layer", "layer": "$balloon", "patch": {"locked": true}},
            ]))?,
        })?;
        let project = session.project();
        let page = project.pages().next().context("a page")?.id;
        let translated = project
            .blocks(page)?
            .into_iter()
            .map(|(block, _)| Translated {
                block,
                source: langid!("ja"),
                text: "Cat".to_owned(),
                placed: Some(json!({})),
            })
            .collect();
        let ops = written(&project, translated, &TranslatorConfig::default());
        session.apply(Edit {
            label: "translate".to_owned(),
            ops,
        })?;
        let translations: Vec<Option<String>> = session
            .project()
            .blocks(page)?
            .into_iter()
            .map(|(_, block)| block.translation.as_ref().map(|text| text.content.text()))
            .collect();
        assert_eq!(translations, [None, Some("Cat".to_owned())]);
        Ok(())
    }

    #[test]
    fn a_language_cldr_doesnt_name_fails() {
        let language = LanguageIdentifier::try_from_str("xx").expect("a tag");
        assert!(name(&language).is_err());
    }

    #[test]
    fn system_prompts_interpolate_target_language() {
        let config = TranslatorConfig {
            target: langid!("ja"),
            ..Default::default()
        };
        assert_eq!(
            system(&config).expect("English names it"),
            DEFAULT_SYSTEM_PROMPT.replace("{target}", "Japanese")
        );
        assert_eq!(
            batch_system(&config).expect("English names it"),
            DEFAULT_BATCH_SYSTEM_PROMPT.replace("{target}", "Japanese")
        );
    }

    #[test]
    fn legacy_custom_prompt_fields_are_ignored_when_deserializing() -> Result<()> {
        let config: TranslatorConfig = serde_json::from_value(json!({
            "target": "en",
            "instructions": "Keep honorifics.",
            "system_prompt": "Custom prompt",
            "batch_system_prompt": "Custom batch prompt"
        }))?;
        assert_eq!(
            system(&config)?,
            DEFAULT_SYSTEM_PROMPT.replace("{target}", "English")
        );
        assert_eq!(
            batch_system(&config)?,
            DEFAULT_BATCH_SYSTEM_PROMPT.replace("{target}", "English")
        );
        Ok(())
    }

    #[test]
    fn pack_chunks_respects_vertex_gemini_schema_context_output_and_payload_budgets() {
        use koharu_llm::rig::{catalog::ModelSpec, providers::registry::ProviderId};

        // Vertex AI Gemini 3.8 Flash: 64-property native response_schema cap.
        let vertex = ProviderId::catalog("vertexai").unwrap();
        let gemini_spec = ModelSpec::new(vertex, "gemini-3.8-flash")
            .with_context_window(1_048_576)
            .with_max_output_tokens(65_536);
        let gemini_policy = AutoBatchPolicy::for_spec(
            &gemini_spec,
            Some("global"),
            Some(Reasoning::Off),
            &GenerationSettings::default(),
        );
        let costs = [
            PageAutoCost {
                local_input_tokens: 1_500,
                estimated_output_tokens: 400,
                texts: 30,
                images: 1,
                payload_bytes: 120_000,
            },
            PageAutoCost {
                local_input_tokens: 1_500,
                estimated_output_tokens: 400,
                texts: 30,
                images: 1,
                payload_bytes: 120_000,
            },
            PageAutoCost {
                local_input_tokens: 1_500,
                estimated_output_tokens: 400,
                texts: 30,
                images: 1,
                payload_bytes: 120_000,
            },
        ];
        // 30 + 30 = 60 <= 64 fits; adding page 2 (90 > 64) starts a new chunk.
        assert_eq!(
            pack_chunks_with_policy(&costs, &gemini_policy, 100, 0),
            VecDeque::from([vec![0, 1], vec![2]])
        );

        // Tight output budget + thinking reserve splits pages even when texts fit.
        let mut small_output = gemini_policy.clone();
        small_output.output_token_limit = Some(4_096);
        small_output.thinking_reserve_tokens = 2_048;
        // Available visible output = (4096 - 2048) * 85% = 1740 tokens.
        let heavy_output = [
            PageAutoCost {
                local_input_tokens: 1_500,
                estimated_output_tokens: 1_000,
                texts: 10,
                images: 1,
                payload_bytes: 100_000,
            },
            PageAutoCost {
                local_input_tokens: 1_500,
                estimated_output_tokens: 1_000,
                texts: 10,
                images: 1,
                payload_bytes: 100_000,
            },
        ];
        assert_eq!(
            pack_chunks_with_policy(&heavy_output, &small_output, 100, 0),
            VecDeque::from([vec![0], vec![1]])
        );

        // Vertex AI Claude: 100-image cap & 28 MiB payload cap.
        let claude_spec = ModelSpec::new(vertex, "claude-sonnet-4-6@default")
            .with_context_window(1_000_000)
            .with_max_output_tokens(128_000);
        let claude_policy = AutoBatchPolicy::for_spec(
            &claude_spec,
            Some("us-east5"),
            None,
            &GenerationSettings::default(),
        );
        let large_payload = [
            PageAutoCost {
                local_input_tokens: 1_600,
                estimated_output_tokens: 200,
                texts: 5,
                images: 1,
                payload_bytes: 16 * 1024 * 1024,
            },
            PageAutoCost {
                local_input_tokens: 1_600,
                estimated_output_tokens: 200,
                texts: 5,
                images: 1,
                payload_bytes: 16 * 1024 * 1024,
            },
        ];
        // 16 MiB + 16 MiB > 28 MiB -> splits into two batches.
        assert_eq!(
            pack_chunks_with_policy(&large_payload, &claude_policy, 100, 0),
            VecDeque::from([vec![0], vec![1]])
        );
    }

    #[test]
    fn all_pages_batching_enables_recursive_halving() {
        assert!(Batching::All.halves());
        assert!(Batching::Auto.halves());
        assert!(Batching::Halving.halves());
        assert!(!Batching::Single.halves());
        assert!(!Batching::Custom { pages: 4 }.halves());
    }

    #[test]
    fn openrouter_vision_disables_batch_api_sync_and_fallback_chunks_respect_mode() {
        let mut cfg = TranslatorConfig {
            model: "openrouter/openai/gpt-5:batch".to_owned(),
            vision: true,
            use_batch_api: true,
            ..TranslatorConfig::default()
        };
        assert!(!cfg.uses_official_batch_api_sync());
        cfg.vision = false;
        assert!(cfg.uses_official_batch_api_sync());

        assert_eq!(
            initial_non_auto_chunks(Batching::Single, 3),
            VecDeque::from([vec![0], vec![1], vec![2]])
        );
        assert_eq!(
            initial_non_auto_chunks(Batching::Custom { pages: 2 }, 5),
            VecDeque::from([vec![0, 1], vec![2, 3], vec![4]])
        );
        assert_eq!(
            initial_non_auto_chunks(Batching::Halving, 4),
            VecDeque::from([vec![0, 1, 2, 3]])
        );
    }

    #[test]
    fn unchanged_translation_still_records_c2pa_target_language() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut session = Session::create(
            dir.path().join("unchanged.khr"),
            koharu_scene::Meta::default(),
        )?;
        session.apply(Edit {
            label: "test".to_owned(),
            ops: serde_json::from_value(json!([
                {"op": "add_page", "id": "$p", "index": 0, "size": {"width": 200, "height": 200}},
                {"op": "add_layer", "page": "$p", "index": 0, "layer": {
                    "kind": "block",
                    "source": {
                        "content": "!?",
                        "language": "ja",
                        "frame": {"box": {"bounds": {"x": 10.0, "y": 10.0, "width": 40.0, "height": 40.0}}}
                    }
                }},
            ]))?,
        })?;
        let project = session.project();
        let page = project.pages().next().context("a page")?.id;
        let (block_id, _) = project
            .blocks(page)?
            .into_iter()
            .next()
            .context("a block")?;
        let config = TranslatorConfig::default();
        let ops = written(
            &project,
            vec![Translated {
                block: block_id,
                source: langid!("ja"),
                text: "!?".to_owned(),
                placed: None,
            }],
            &config,
        );
        session.apply(Edit {
            label: "translate".to_owned(),
            ops,
        })?;
        let project = session.project();
        let layer = project.layer(block_id)?;
        let target = layer
            .attributes
            .get("c2pa")
            .and_then(|c| c.get("translation"))
            .and_then(|t| t.get("parameters"))
            .and_then(|p| p.get("targetLanguage"))
            .and_then(Value::as_str);
        assert_eq!(target, Some(config.target.to_string().as_str()));
        Ok(())
    }
}

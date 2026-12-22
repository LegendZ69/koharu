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
    GenerationSettings, SafetyFilter,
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

pub(crate) use self::conversation::{Conversation, Conversations};
use self::{conversation::Exchange, turn::Turn};
use super::{Failed, Member, Stopped, Task, action, amortize, key, writable};
use crate::{Event, PipelineConfig, Stage, TokenUsage, event::now_ms};

/// How pages are grouped into LLM translation requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, specta::Type)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Batching {
    /// One page per request (default).
    #[default]
    Single,
    /// Sized to fit the model's context window, halving on overflow or cut-off.
    Auto,
    /// All ready pages together, halving on overflow or cut-off down to one page.
    Halving,
    /// All ready pages in one request, recursively halving on failure down to one page.
    All,
    /// Fixed number of pages per request.
    Custom { pages: u32 },
}

/// Pages packed per rolling chunk when streaming `Batching::Auto` while
/// earlier pages are still being detected / OCR'd.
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

/// Conservative image token cost per page at `SIGHT` px when packing `Auto` batches.
const AUTO_IMAGE_TOKENS: u64 = 1200;
/// Cap on text entries packed into a single `Auto` request to avoid output truncation.
pub(crate) const AUTO_MAX_TEXTS: usize = 200;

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
    /// How ready pages are grouped into translation requests.
    pub batching: Batching,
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

/// A page's texts, the page as a JPEG in base 64 when the model sees it, and
/// the pages before it.
struct Page {
    /// Each block and its source's language.
    blocks: Vec<(LayerId, LanguageIdentifier)>,
    texts: Vec<String>,
    image: Option<String>,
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
    let single_sys = system(&translator)?;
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
            page.image.as_deref(),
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
    let mut queue: VecDeque<Vec<usize>> = match translator.batching {
        Batching::Auto => auto_chunks(&loaded, &model, &batch_sys),
        _ => VecDeque::from([(0..loaded.len()).collect()]),
    };
    let cancel = loaded[0].0.cancel.clone();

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
                page.image.as_deref(),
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
                (page.texts.as_slice(), page.image.as_deref())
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

/// Packs pages greedily for `Batching::Auto` using the model's context window
/// and a conservative cap on total texts per request.
fn auto_chunks(
    loaded: &[(Member, Page)],
    model: &DynModel<Completion>,
    system_prompt: &str,
) -> VecDeque<Vec<usize>> {
    let spec = model.spec();
    let supports_image = spec.is_some_and(|spec| spec.input.image);
    let system_tokens = estimate_message_tokens(&Message::System {
        content: system_prompt.to_owned(),
    });
    let token_budget = spec
        .and_then(|spec| spec.input_limit())
        .map(|limit| u64::from(limit).saturating_sub(system_tokens) / 2);
    let page_costs: Vec<(u64, usize)> = loaded
        .iter()
        .map(|(_, page)| {
            let keys = turn::keys(page.texts.len());
            let text_tokens =
                estimate_message_tokens(&Message::user(turn::numbered(&keys, &page.texts)));
            let image_tokens = if supports_image && page.image.is_some() {
                AUTO_IMAGE_TOKENS
            } else {
                0
            };
            (text_tokens + image_tokens, page.texts.len())
        })
        .collect();
    pack_chunks(&page_costs, token_budget, AUTO_MAX_TEXTS)
}

fn pack_chunks(
    page_costs: &[(u64, usize)],
    token_budget: Option<u64>,
    max_texts: usize,
) -> VecDeque<Vec<usize>> {
    let mut chunks = VecDeque::new();
    let mut current = Vec::new();
    let mut tokens = 0u64;
    let mut texts = 0usize;
    for (idx, &(page_tokens, page_texts)) in page_costs.iter().enumerate() {
        let over_tokens = token_budget.is_some_and(|budget| tokens + page_tokens > budget);
        let over_texts = texts + page_texts > max_texts;
        if !current.is_empty() && (over_tokens || over_texts) {
            chunks.push_back(std::mem::take(&mut current));
            tokens = 0;
            texts = 0;
        }
        current.push(idx);
        tokens = tokens.saturating_add(page_tokens);
        texts = texts.saturating_add(page_texts);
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

/// `scan` at `SIGHT` as a JPEG in base 64. Each pixel averages the scan's
/// under it: a fraction of Lanczos's time, and the page is on the
/// translation's critical path.
fn sight(scan: &image::DynamicImage) -> Result<String> {
    let page = scan.thumbnail(SIGHT, SIGHT).to_rgb8();
    let mut bytes = Vec::new();
    page.write_to(
        &mut std::io::Cursor::new(&mut bytes),
        image::ImageFormat::Jpeg,
    )?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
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
    fn pack_chunks_respects_token_and_text_budgets() {
        let costs = [
            (400, 10),
            (400, 10),
            (400, 10),
            (1500, 5),
            (200, 196),
            (200, 10),
        ];
        let chunks = pack_chunks(&costs, Some(1000), 200);
        assert_eq!(
            chunks,
            VecDeque::from([vec![0, 1], vec![2], vec![3], vec![4], vec![5]])
        );
        let unlimited = pack_chunks(&[(500, 10), (500, 10)], None, 200);
        assert_eq!(unlimited, VecDeque::from([vec![0, 1]]));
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

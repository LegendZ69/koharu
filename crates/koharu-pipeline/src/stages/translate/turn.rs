//! A page's turn of the conversation.

use std::io;

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use koharu_llm::{
    GenerationSettings, KOHARU, PromptError, SafetyFilter,
    rig::{
        completion::{
            GenerationOptions, Message, Reasoning, Usage,
            message::{DocumentSourceKind, Image, ImageMediaType, UserContent},
        },
        driver::DynModel,
        error::{ErrorKind, ErrorReport, FailureClass},
        operation::Completion,
        structured_output::json_in_text,
    },
};
use rig_memory::estimate_message_tokens;
use serde::Serialize as _;
use serde_json::{Map, Value, json};

use super::{Conversation, Exchange};
use crate::stages::Failed;

pub(super) struct Turn<'a> {
    system: String,
    target: String,
    page: String,
    keys: Vec<String>,
    texts: Vec<String>,
    /// Number of pages in the turn (used to scale `max_tokens` for multi-page batches).
    pages: usize,
    /// One optional page image per page in the turn.
    images: Vec<Option<&'a str>>,
    batched: bool,
    reasoning: Option<Reasoning>,
    generation: GenerationSettings,
    safety_filter: SafetyFilter,
}

impl<'a> Turn<'a> {
    pub(super) fn new(
        system: String,
        target: String,
        texts: &'a [String],
        image: Option<&'a str>,
        reasoning: Option<Reasoning>,
        generation: GenerationSettings,
        safety_filter: SafetyFilter,
    ) -> Self {
        let keys = keys(texts.len());
        Self {
            system,
            target,
            page: numbered(&keys, texts),
            keys,
            texts: texts.to_vec(),
            pages: 1,
            images: vec![image],
            batched: false,
            reasoning,
            generation,
            safety_filter,
        }
    }

    /// One turn carrying several pages together, keyed `pXX_YY` in page and
    /// reading order so every page's answer maps back unambiguously.
    pub(super) fn new_batch(
        system: String,
        target: String,
        pages: &[(&'a [String], Option<&'a str>)],
        reasoning: Option<Reasoning>,
        generation: GenerationSettings,
        safety_filter: SafetyFilter,
    ) -> Self {
        let counts: Vec<usize> = pages.iter().map(|(texts, _)| texts.len()).collect();
        let keys = batch_keys(&counts);
        let texts: Vec<String> = pages
            .iter()
            .flat_map(|(texts, _)| texts.iter().cloned())
            .collect();
        let page = numbered(&keys, &texts);
        let images = pages.iter().map(|(_, image)| *image).collect();
        Self {
            system,
            target,
            page,
            keys,
            texts,
            pages: counts.len(),
            images,
            batched: true,
            reasoning,
            generation,
            safety_filter,
        }
    }

    /// The page's translations and reported token usage, asked after as many
    /// exchanges of `history` as `conversation` finds room for.
    pub(super) async fn take(
        self,
        conversation: &mut Conversation,
        history: &[Exchange],
        model: &DynModel<Completion>,
    ) -> Result<(Vec<String>, Usage)> {
        let message = self.message(model);
        // What every request sends beside the history, as rig estimates it.
        let system = Message::System {
            content: self.system.clone(),
        };
        let asked = estimate_message_tokens(&system) + estimate_message_tokens(&message);
        let window = conversation.window(history, asked, model);
        let mut answer = self.ask(model, &message, window).await?;
        // A small model can answer a page with its answer to the page
        // before, word for word, as Index-Translate 2B did on one of 16
        // Blue Archive pages; without that answer to copy, it reads the page.
        if !self.batched && self.echoes(&answer.translations, history.last()) {
            tracing::info!("the answer echoed the page before's; asking again without the history");
            answer = self.ask(model, &message, &[]).await?;
        }
        conversation.record(window, answer.sent, asked, &answer.usage);
        Ok((answer.translations, answer.usage))
    }

    /// The answer to `message` after `history`, asked again in each way that
    /// may help when it got none.
    async fn ask<'h>(
        &self,
        model: &DynModel<Completion>,
        message: &Message,
        history: &'h [Exchange],
    ) -> Result<Answer<'h>> {
        let mut options = GenerationOptions::default();
        if let Some(reasoning) = self.reasoning {
            options = options.reasoning(reasoning);
        }
        // Koharu's own models get the target as their chat template's
        // `target_lang`, which PLaMo 3 Translate's reads; a hosted model would
        // refuse the parameter.
        let extra = match model.spec().map(|spec| spec.provider.vendor()) {
            Some(KOHARU) => {
                let mut map = Map::new();
                map.insert("target_lang".to_owned(), json!(self.target));
                Some(map)
            }
            _ => None,
        };
        let agent = koharu_llm::answers_with(
            model,
            schema(&self.keys)?,
            &self.generation,
            self.safety_filter,
            self.pages,
            extra,
        )
        .preamble(&self.system)
        .options(options)
        .build();
        let request = async |Attempt { sent, temperature }: Attempt<'h>| {
            let mut rate_limit_attempt: u32 = 0;
            let response = loop {
                let history = sent.iter().flat_map(|it| it.messages.iter().cloned());
                let mut request = agent.prompt(message.clone()).history(history);
                if let Some(temperature) = temperature {
                    request = request.temperature(temperature);
                }
                match request.await {
                    Ok(response) => break response,
                    Err(error) => {
                        // Also auto-retry rate limits delivered mid-stream (e.g.
                        // SSE error frames arriving after HTTP 200).
                        if let Some(report) = prompt_report(&error)
                            && let Some(delay) =
                                koharu_llm::rate_limit_wait(&report, rate_limit_attempt)
                        {
                            rate_limit_attempt = rate_limit_attempt.saturating_add(1);
                            let status = report.http_status.or(Some(429));
                            tracing::warn!(
                                attempt = rate_limit_attempt,
                                status,
                                "translation stream rate limited ({error}); asking again in {delay:?}"
                            );
                            koharu_llm::notify_retry(koharu_llm::RetryNotice {
                                attempt: rate_limit_attempt,
                                status,
                                rate_limited: true,
                                wait: delay,
                                reason: error.to_string(),
                            });
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                        return Err(Missed::from(error));
                    }
                }
            };
            // rig holds the answer to the schema, so what's left to refuse is
            // a blank text or unexpected encoding mojibake.
            let raw_translations =
                answers(&response.output(), &self.keys).map_err(|error| Missed {
                    why: Some(Refusal::Blank),
                    error,
                })?;
            let translations = sanitize_translations(&self.keys, &self.texts, raw_translations)
                .map_err(|error| Missed {
                    why: Some(Refusal::Mojibake),
                    error,
                })?;
            // The first call's covers the system prompt, the history, and the
            // page; one asked again also read the first answer.
            let usage = response
                .completion_calls
                .first()
                .map_or_else(Usage::default, |call| call.usage);
            Ok(Answer {
                translations,
                usage,
                sent,
            })
        };
        let first = Attempt {
            sent: history,
            temperature: None,
        };
        let mut missed: Missed = match request(first).await {
            Ok(answer) => return Ok(answer),
            Err(missed) => missed,
        };
        for attempt in remedies(missed.why, model, history) {
            tracing::info!(
                exchanges = attempt.sent.len(),
                temperature = attempt.temperature,
                "asking the page again"
            );
            match request(attempt).await {
                Ok(answer) => return Ok(answer),
                Err(again) => missed = again,
            }
        }
        Err(missed.into())
    }

    /// The page's texts, after the page image(s) when the model sees them; a
    /// model that reads no images goes without them.
    pub(super) fn message(&self, model: &DynModel<Completion>) -> Message {
        let mut content = Vec::new();
        let supports_image = model.spec().is_some_and(|spec| spec.input.image);
        let mut warned = false;
        for (index, image) in self.images.iter().enumerate() {
            match image {
                Some(image) if supports_image => {
                    if self.batched {
                        content.push(UserContent::text(format!("Page {}:", index + 1)));
                    }
                    content.push(UserContent::Image(Image {
                        data: DocumentSourceKind::Base64((*image).to_owned()),
                        media_type: Some(ImageMediaType::JPEG),
                        detail: None,
                        native: None,
                    }));
                }
                Some(_) if !warned => {
                    warned = true;
                    tracing::warn!("the translation model reads no images; leaving the page's out")
                }
                _ => {}
            }
        }
        content.push(UserContent::text(self.page.clone()));
        Message::from(content)
    }

    /// Whether `translations` repeat the `last` page's, in order, for at least
    /// two texts and half of them, though the texts differ.
    fn echoes(&self, translations: &[String], last: Option<&Exchange>) -> bool {
        let Some(last) = last else {
            return false;
        };
        let same = translations
            .iter()
            .zip(&last.translations)
            .filter(|(new, old)| new == old)
            .count();
        last.texts != self.texts && same >= 2 && 2 * same >= translations.len()
    }
}

/// A request for a page.
struct Attempt<'h> {
    /// The history it sends.
    sent: &'h [Exchange],
    /// Its temperature; the model's own when unset.
    temperature: Option<f64>,
}

/// A page's translations, and the request that got them.
struct Answer<'h> {
    translations: Vec<String>,
    /// What the provider counted for the request.
    usage: Usage,
    /// The history the request sent.
    sent: &'h [Exchange],
}

/// Why a page got no answer it can take, which is the page's alone: a request
/// that failed otherwise would fail for the next page too.
#[derive(Clone, Copy)]
enum Refusal {
    /// The provider blocked the page, or its answer, for its content.
    Blocked,
    /// The page doesn't fit the model's window.
    TooLong,
    /// The answer was cut off.
    CutOff,
    /// The answer doesn't fit its schema.
    Misfit,
    /// The answer leaves a text blank, which the schema allows. A sentence
    /// split over balloons can end in fewer of them in the target, and leave
    /// the last with nothing.
    Blank,
    /// The answer contains garbled UTF-8/Latin-1 mojibake (e.g. `Ã£Â...`) for a
    /// normal source block.
    Mojibake,
}

/// A request that got a page no translations.
struct Missed {
    /// Why, when it's the page's alone.
    why: Option<Refusal>,
    error: anyhow::Error,
}

fn prompt_report(error: &PromptError) -> Option<ErrorReport> {
    match error {
        PromptError::Report(report) => Some(report.clone()),
        PromptError::Provider(provider) => Some(provider.report()),
        _ => None,
    }
}

fn is_schema_or_payload_limit(report: &ErrorReport) -> bool {
    if report.http_status == Some(413) {
        return true;
    }
    let body = report
        .provider_response
        .as_ref()
        .map(ToString::to_string)
        .unwrap_or_default();
    let haystack = format!("{} {}", report.message, body).to_ascii_lowercase();
    [
        "too many states",
        "schema produces a constraint",
        "schema is too complex",
        "too many properties",
        "payload size exceeds",
        "request entity too large",
        "request too large",
    ]
    .iter()
    .any(|needle| haystack.contains(needle))
}

/// Whether a multi-page batch failure can plausibly succeed when split into
/// smaller batches, as opposed to an account/auth/model-configuration failure.
pub(super) fn is_batch_splittable(error: &anyhow::Error) -> bool {
    if error.is::<Failed>() {
        return true;
    }
    let Some(prompt) = error.downcast_ref::<PromptError>() else {
        return false;
    };
    if matches!(
        prompt,
        PromptError::Cancelled { .. }
            | PromptError::OutputSchemaMismatch { .. }
            | PromptError::MaxTurns { .. }
    ) {
        return true;
    }
    let Some(report) = prompt_report(prompt) else {
        return false;
    };
    if matches!(report.http_status, Some(401 | 402 | 403 | 404 | 429)) {
        return false;
    }
    if matches!(
        report.failure_class(),
        FailureClass::Auth | FailureClass::RateLimited
    ) {
        return false;
    }
    !matches!(
        report.kind,
        ErrorKind::Denied | ErrorKind::HandlerUnavailable | ErrorKind::Url
    )
}

impl From<PromptError> for Missed {
    fn from(error: PromptError) -> Self {
        let report = prompt_report(&error);
        let why = match &error {
            _ if report.as_ref().is_some_and(|report| report.refusal) => Some(Refusal::Blocked),
            _ if report.as_ref().is_some_and(|report| {
                report.is_context_overflow() || is_schema_or_payload_limit(report)
            }) =>
            {
                Some(Refusal::TooLong)
            }
            // rig words an answer that was cut off as a cancelled run.
            PromptError::Cancelled { .. } => Some(Refusal::CutOff),
            PromptError::OutputSchemaMismatch { .. } => Some(Refusal::Misfit),
            _ => None,
        };
        let error = match error {
            PromptError::Cancelled { reason, .. } => anyhow!(reason),
            error => error.into(),
        };
        Self { why, error }
    }
}

impl From<Missed> for anyhow::Error {
    fn from(Missed { why, error }: Missed) -> Self {
        match why {
            Some(_) => Failed(error).into(),
            None => error,
        }
    }
}

/// How a page that got no answer after `history`, for `why`, is asked again,
/// in turn.
fn remedies<'h>(
    why: Option<Refusal>,
    model: &DynModel<Completion>,
    history: &'h [Exchange],
) -> Vec<Attempt<'h>> {
    let spec = model.spec();
    let after = |sent| Attempt {
        sent,
        temperature: None,
    };
    let newer = &history[history.len().div_ceil(2)..];
    match why {
        // A local model decodes greedily or close to it, and would answer the
        // same way, such as one that kept repeating itself. OpenAI's Whisper
        // falls back so (`decode_with_fallback`, whisper/transcribe.py at
        // 86098128).
        Some(Refusal::CutOff | Refusal::Blank | Refusal::Mojibake)
            if spec.is_some_and(|it| it.provider.vendor() == KOHARU) =>
        {
            [0.4, 0.8]
                .map(|temperature| Attempt {
                    sent: history,
                    temperature: Some(temperature),
                })
                .into()
        }
        // A hosted model samples, so it can fill every text cleanly the next time.
        Some(Refusal::Blank | Refusal::Mojibake) => vec![after(history)],
        _ if history.is_empty() => Vec::new(),
        // The history may be what's blocked.
        Some(Refusal::Blocked) => vec![after(&[])],
        Some(Refusal::TooLong) => vec![after(newer)],
        // A model that doesn't say its window cuts an answer off at its end.
        Some(Refusal::CutOff) if spec.is_none_or(|it| it.input_limit().is_none()) => {
            vec![after(newer)]
        }
        _ => Vec::new(),
    }
}

/// A key for each of `count` texts, numbered from 1 and padded to one width,
/// so they sort in reading order wherever an object's keys are sorted. The
/// width has a digit to spare, so every key opens with a 0: JavaScript puts
/// a key that reads as a whole number, such as `10`, at the front of an
/// object, and LM Studio, which parses the schema so, would ask for the
/// answer's texts in that order.
pub(super) fn keys(count: usize) -> Vec<String> {
    let width = count.to_string().len() + 1;
    (1..=count)
        .map(|number| format!("{number:0width$}"))
        .collect()
}

/// Compound keys `p{page}_{text}` padded so they sort strictly in page and
/// reading order for a multi-page batch.
pub(super) fn batch_keys(counts: &[usize]) -> Vec<String> {
    let page_width = counts.len().max(1).to_string().len();
    let text_width = counts
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .max(1)
        .to_string()
        .len();
    counts
        .iter()
        .enumerate()
        .flat_map(|(page, &count)| {
            let page_number = page + 1;
            (1..=count).map(move |text| format!("p{page_number:0page_width$}_{text:0text_width$}"))
        })
        .collect()
}

/// Compound keys `p{page}_{text}` for a single page submitted inside an
/// asynchronous batch job (like Vertex AI Batch Inference), so every row carries
/// a unique page prefix that correlates output shards deterministically.
pub(super) fn batch_item_keys(page_number: usize, page_width: usize, count: usize) -> Vec<String> {
    let text_width = count.max(1).to_string().len();
    (1..=count)
        .map(|text| format!("p{page_number:0page_width$}_{text:0text_width$}"))
        .collect()
}

/// The page as a JSON object of `keys` to `texts`, a text a line.
pub(super) fn numbered(keys: &[String], texts: &[String]) -> String {
    format!("{:#}", object(keys, texts))
}

/// The answer of `translations` to `keys` as a local model writes one: on one
/// line, with the separators koharu-llm's grammar holds it to (`grammar` in
/// `local/wire.rs`), so the history never shows the model an answer laid out
/// as it can't write one.
pub(super) fn answer(keys: &[String], translations: &[String]) -> String {
    let mut bytes = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, Separators);
    object(keys, translations)
        .serialize(&mut serializer)
        .expect("a JSON value writes to memory");
    String::from_utf8(bytes).expect("serde_json writes UTF-8")
}

/// serde_json's compact form with the grammar's separators.
struct Separators;

impl serde_json::ser::Formatter for Separators {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_object_key(out, first)
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        match first {
            true => Ok(()),
            false => out.write_all(b", "),
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}

/// A JSON object of `keys` to `texts`.
fn object(keys: &[String], texts: &[String]) -> Value {
    Value::Object(
        keys.iter()
            .cloned()
            .zip(texts.iter().cloned().map(Value::String))
            .collect(),
    )
}

/// Raw JSON schema value for an object with a required string for each of `keys`.
pub(super) fn schema_value(keys: &[String]) -> Value {
    let properties: Map<String, Value> = keys
        .iter()
        .map(|key| (key.clone(), json!({"type": "string"})))
        .collect();
    json!({
        "type": "object",
        "properties": properties,
        "required": keys,
        "additionalProperties": false,
    })
}

/// An object with a string for each of `keys`. Every property is required,
/// so rig's rewrite toward strict mode leaves it as it is.
fn schema(keys: &[String]) -> Result<schemars::Schema> {
    schemars::Schema::try_from(schema_value(keys)).context("the answer's schema isn't valid")
}

/// Parses a JSON response against `keys` and applies corruption/mojibake checks.
pub(super) fn parse_and_sanitize(
    answer: &str,
    keys: &[String],
    sources: &[String],
) -> Result<Vec<String>> {
    let raw = answers(answer, keys)?;
    sanitize_translations(keys, sources, raw)
}

/// The translation for each of `keys` in `answer`, which must hold exactly
/// those keys, each a text that isn't blank. A model asked in its prompt can
/// write prose or a code fence around it.
fn answers(answer: &str, keys: &[String]) -> Result<Vec<String>> {
    let mut answer: Map<String, Value> =
        json_in_text(answer).context("the answer isn't a JSON object")?;
    let translations = keys
        .iter()
        .map(|key| match answer.remove(key) {
            Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.trim().to_owned()),
            Some(Value::String(_)) => bail!("the answer leaves text {key} blank"),
            Some(_) => bail!("the answer for text {key} isn't text"),
            None => bail!("the answer leaves text {key} out"),
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(answer.is_empty(), "the answer has texts the page doesn't");
    Ok(translations)
}

fn is_cp1252_mojibake_trail(ch: char) -> bool {
    matches!(
        ch,
        '\u{0080}'
            ..='\u{00BF}'
                | '€'
                | '‚'
                | 'ƒ'
                | '„'
                | '…'
                | '†'
                | '‡'
                | 'ˆ'
                | '‰'
                | 'Š'
                | '‹'
                | 'Œ'
                | 'Ž'
                | '‘'
                | '’'
                | '“'
                | '”'
                | '•'
                | '–'
                | '—'
                | '˜'
                | '™'
                | 'š'
                | '›'
                | 'œ'
                | 'ž'
                | 'Ÿ'
                | 'Â'
                | 'Æ'
    )
}

/// Whether `text` looks like UTF-8 bytes mis-decoded as Latin-1 / Windows-1252
/// (e.g. `Ã¥Â¾?◆Ã£ÂÂ›?`, `Ã£â€š%Ã£ÂÂ“?`, `Ã¦Â¿â€¡Ã¥Â¡Ã¨Â£?`).
pub(super) fn is_mojibake_output(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return false;
    }
    let replacement_count = chars.iter().filter(|&&c| c == '\u{FFFD}').count();
    if replacement_count >= 2 {
        return true;
    }

    let mut pairs = 0usize;
    let mut strong_cjk_mojibake = false;
    let mut i = 0;
    while i + 1 < chars.len() {
        let a = chars[i];
        let b = chars[i + 1];
        let matched = match a {
            'Ã' if is_cp1252_mojibake_trail(b) => {
                if matches!(b, '£' | '¥' | '¦' | '¨' | '©' | '¤' | '§' | 'Â' | 'Æ') {
                    strong_cjk_mojibake = true;
                }
                true
            }
            'Â' if is_cp1252_mojibake_trail(b) => true,
            'â' if matches!(
                b,
                '€' | '‚'
                    | '„'
                    | '†'
                    | '‡'
                    | 'ˆ'
                    | '‰'
                    | 'Š'
                    | '‹'
                    | 'Œ'
                    | 'Ž'
                    | '‘'
                    | '’'
                    | '“'
                    | '”'
                    | '•'
                    | '–'
                    | '—'
                    | '˜'
                    | '™'
                    | 'š'
                    | '›'
                    | 'œ'
                    | 'ž'
                    | 'Ÿ'
                    | '\u{0080}'..='\u{00BF}'
            ) =>
            {
                if matches!(b, '€' | '‚')
                    && chars
                        .get(i + 2)
                        .copied()
                        .is_some_and(is_cp1252_mojibake_trail)
                {
                    strong_cjk_mojibake = true;
                }
                true
            }
            'ï' if matches!(b, '¼' | '½' | '¾' | '»') => {
                strong_cjk_mojibake = true;
                true
            }
            _ => false,
        };
        if matched {
            pairs += 1;
            i += 2;
        } else {
            i += 1;
        }
    }

    if pairs >= 2 {
        return true;
    }
    if pairs == 1 && (strong_cjk_mojibake || replacement_count >= 1) {
        let has_glitch = chars.iter().any(|&c| {
            matches!(
                c,
                '◆' | '■' | '▲' | '▼' | '?' | '%' | '@' | '→' | '\u{FFFD}'
            )
        });
        if has_glitch {
            return true;
        }
    }
    false
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{30FF}' | '\u{3400}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
    )
}

fn is_glitch_symbol(ch: char) -> bool {
    matches!(
        ch,
        '?' | '◆' | '■' | '▲' | '▼' | '%' | '@' | '→' | '←' | '\u{FFFD}'
    )
}

/// Whether `text` is intentionally corrupted / Shift-JIS horror mojibake
/// (including OCR-read `縺` -> `練`/`繰`/`縄`/`纏`/`緩` interleaved with symbols).
pub(super) fn is_corrupted_source(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let shift_jis_leads = chars
        .iter()
        .filter(|&&c| matches!(c, '縺' | '繝' | '繧' | '蛻' | '螳' | '驛' | '鬯' | '隴'))
        .count();
    if shift_jis_leads >= 2 {
        return true;
    }

    let ocr_moji_leads = chars
        .iter()
        .filter(|&&c| matches!(c, '縺' | '繝' | '練' | '繰' | '縄' | '纏' | '緩'))
        .count();

    // Ignore a single decorative leading bullet (`■`/`◆`) or trailing question mark (`?`).
    let mut glitch_count = 0usize;
    let mut distinct_glitches = std::collections::HashSet::new();
    for (idx, &ch) in chars.iter().enumerate() {
        if !is_glitch_symbol(ch) {
            continue;
        }
        if idx == 0 && matches!(ch, '■' | '◆') {
            continue;
        }
        if idx + 1 == chars.len()
            && ch == '?'
            && chars.len() > 1
            && !is_glitch_symbol(chars[idx - 1])
        {
            continue;
        }
        glitch_count += 1;
        distinct_glitches.insert(ch);
    }

    if ocr_moji_leads >= 2 && glitch_count >= 2 {
        return true;
    }
    if ocr_moji_leads >= 3 && glitch_count >= 1 {
        return true;
    }
    let cjk_count = chars.iter().filter(|&&c| is_cjk(c)).count();
    cjk_count >= 4 && glitch_count >= 3 && distinct_glitches.len() >= 2
}

/// Broader corruption hint used only when the model already emitted mojibake
/// (catches short horror-mojibake blocks like `に入蟲ォ練ェ腕怜?`).
fn has_source_corruption_hint(text: &str) -> bool {
    if is_corrupted_source(text) {
        return true;
    }
    let has_moji_lead = text
        .chars()
        .any(|c| matches!(c, '縺' | '繝' | '練' | '繰' | '縄' | '纏' | '緩'));
    let has_symbol = text.chars().any(is_glitch_symbol);
    has_moji_lead && has_symbol
}

/// Keeps intentionally corrupted/mojibake source bubbles untouched (returning
/// the exact source text so `written()` leaves the original artwork intact),
/// and rejects unexpected mojibake output on normal dialogue so the turn retries.
fn sanitize_translations(
    keys: &[String],
    sources: &[String],
    translations: Vec<String>,
) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(translations.len());
    for ((key, source), translated) in keys.iter().zip(sources).zip(translations) {
        if is_corrupted_source(source) {
            out.push(source.clone());
        } else if is_mojibake_output(&translated) {
            if has_source_corruption_hint(source) {
                out.push(source.clone());
            } else {
                bail!("the answer for text {key} contains garbled mojibake");
            }
        } else {
            out.push(translated);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use koharu_llm::rig::completion::FinishReason;
    use rig_core::{
        catalog::ModelSpec,
        providers::registry::ProviderId,
        test_utils::{MockCompletionModel, MockTurn},
    };

    use super::*;

    #[tokio::test]
    async fn a_local_answer_cut_off_is_asked_for_again_sampled() -> Result<()> {
        let mock = MockCompletionModel::from_turns([
            MockTurn::text(r#"{"01": "Aaaaaa"#).with_finish_reason(FinishReason::Length),
            MockTurn::text(r#"{"01": "Argh!"}"#),
        ])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let texts = ["ぎゃああ".to_owned()];
        let (answer, _) = Turn::new(
            "Translate.".to_owned(),
            "en".to_owned(),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &mock.clone().erase())
        .await?;
        assert_eq!(answer, ["Argh!"]);
        let requests = mock.requests();
        let temperatures: Vec<_> = requests.iter().map(|asked| asked.temperature).collect();
        assert_eq!(temperatures, [None, Some(0.4)]);
        Ok(())
    }

    #[tokio::test]
    async fn an_answer_with_a_blank_text_is_asked_for_again() -> Result<()> {
        let mock = MockCompletionModel::from_turns([
            MockTurn::text(r#"{"01": "I found your umbrella.", "02": ""}"#),
            MockTurn::text(r#"{"01": "Your umbrella?", "02": "I found it."}"#),
        ]);
        let texts = ["君の傘を".to_owned(), "見つけたんだ".to_owned()];
        let (answer, _) = Turn::new(
            "Translate.".to_owned(),
            "en".to_owned(),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &mock.erase())
        .await?;
        assert_eq!(answer, ["Your umbrella?", "I found it."]);
        Ok(())
    }

    #[test]
    fn keys_sort_in_reading_order_and_none_is_a_whole_number() {
        let mut sorted = keys(12);
        sorted.sort();
        assert_eq!(sorted, keys(12));
        assert_eq!(keys(12)[0], "001");
        assert!(keys(12).iter().all(|key| key.starts_with('0')));
    }

    #[test]
    fn an_answer_must_hold_every_text_and_no_other() {
        let keys = keys(2);
        assert_eq!(
            answers(r#"{"01": " One ", "02": "Two"}"#, &keys).expect("an answer"),
            ["One", "Two"]
        );
        assert!(answers(r#"{"01": "One"}"#, &keys).is_err());
        assert!(answers(r#"{"01": "One", "02": " "}"#, &keys).is_err());
        assert!(answers(r#"{"01": "One", "02": "Two", "03": "Three"}"#, &keys).is_err());
        assert!(answers("One, Two", &keys).is_err());
        let fenced = indoc! {r#"
            ```json
            {"01": "One", "02": "Two"}
            ```"#
        };
        assert_eq!(answers(fenced, &keys).expect("an answer"), ["One", "Two"]);
    }

    #[test]
    fn batch_keys_sort_in_page_and_reading_order() {
        let counts = [2, 10, 1, 1, 1, 1, 1, 1, 1, 1];
        let generated = batch_keys(&counts);
        let mut sorted = generated.clone();
        sorted.sort();
        assert_eq!(sorted, generated);
        assert_eq!(generated[0], "p01_01");
        assert_eq!(generated[2], "p02_01");
        assert_eq!(generated[11], "p02_10");
        assert_eq!(generated.last().map(String::as_str), Some("p10_01"));
    }

    #[tokio::test]
    async fn batch_turn_returns_all_pages_translations_in_order() -> Result<()> {
        let mock = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"p1_1": "Hello", "p1_2": "World", "p2_1": "Bye"}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let p1 = ["こんにちは".to_owned(), "世界".to_owned()];
        let p2 = ["じゃあね".to_owned()];
        let (answer, _) = Turn::new_batch(
            "Translate.".to_owned(),
            "en".to_owned(),
            &[(&p1, None), (&p2, None)],
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &mock.erase())
        .await?;
        assert_eq!(answer, ["Hello", "World", "Bye"]);
        Ok(())
    }

    #[tokio::test]
    async fn gemini_oversized_schema_switches_to_prompted_json_mode() -> Result<()> {
        let count = 70;
        let texts: Vec<String> = (1..=count).map(|i| format!("文{i}")).collect();
        let reply: Map<String, Value> = keys(count)
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, Value::String(format!("Line {}", i + 1))))
            .collect();
        let mock =
            MockCompletionModel::from_turns([MockTurn::text(Value::Object(reply).to_string())])
                .priced_as(ModelSpec::new(
                    ProviderId::declare("gcp.gemini")?,
                    "gemini-2.5-flash",
                ));
        let (answer, _) = Turn::new(
            "Translate.".to_owned(),
            "en".to_owned(),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &mock.clone().erase())
        .await?;
        assert_eq!(answer.len(), count);
        let requests = mock.requests();
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].output_schema.is_none(),
            "Gemini >64-property request must omit native output_schema to avoid 400 too-many-states"
        );
        let mime = requests[0]
            .additional_params
            .as_ref()
            .and_then(|p| p.get("generationConfig"))
            .and_then(|c| c.get("responseMimeType"))
            .and_then(Value::as_str);
        assert_eq!(mime, Some("application/json"));
        Ok(())
    }

    #[test]
    fn gemini_schema_too_many_states_is_classified_as_splittable_failure() {
        let schema_err = PromptError::Report(ErrorReport {
            http_status: Some(400),
            ..ErrorReport::new(
                ErrorKind::Provider,
                "ProviderResponseError: status 400 Bad Request: The specified schema produces a constraint that has too many states for serving.",
            )
        });
        let missed = Missed::from(schema_err);
        assert!(matches!(missed.why, Some(Refusal::TooLong)));
        let err: anyhow::Error = missed.into();
        assert!(err.is::<Failed>());
        assert!(is_batch_splittable(&err));

        let payload_err = PromptError::Report(ErrorReport {
            http_status: Some(413),
            ..ErrorReport::new(ErrorKind::Provider, "Request Entity Too Large")
        });
        let missed = Missed::from(payload_err);
        assert!(matches!(missed.why, Some(Refusal::TooLong)));
        let err: anyhow::Error = missed.into();
        assert!(is_batch_splittable(&err));

        let auth_err = PromptError::Report(ErrorReport {
            http_status: Some(401),
            ..ErrorReport::new(ErrorKind::Denied, "Invalid API key")
        });
        let missed = Missed::from(auth_err);
        assert!(missed.why.is_none());
        let err: anyhow::Error = missed.into();
        assert!(!is_batch_splittable(&err));

        let payment_err = PromptError::Report(ErrorReport {
            http_status: Some(402),
            ..ErrorReport::new(
                ErrorKind::ProviderResponse,
                "Your prepayment credits are depleted.",
            )
        });
        let missed = Missed::from(payment_err);
        assert!(missed.why.is_none());
        let err: anyhow::Error = missed.into();
        assert!(!is_batch_splittable(&err));

        let rate_err = PromptError::Report(ErrorReport {
            http_status: Some(429),
            ..ErrorReport::new(ErrorKind::ProviderResponse, "Too Many Requests")
        });
        let missed = Missed::from(rate_err);
        assert!(missed.why.is_none());
        let err: anyhow::Error = missed.into();
        assert!(!is_batch_splittable(&err));
    }

    #[test]
    fn detects_mojibake_and_corrupted_sources_without_false_positives() {
        // Real horror-manga mojibake bubbles & Gemini CP1252 mojibake outputs.
        assert!(is_corrupted_source("練雁セ?◆練帳?ゆ■纏?▲練イ雲キ練」練濫"));
        assert!(is_corrupted_source("繰ゆ%練薙?一岬蝋-練ィ練九→練?@"));
        assert!(is_corrupted_source(
            "練??ゆそ縄シ縄ウ縄シ諸阪?綱ュ網の練ォ練力■緩?▲連"
        ));
        assert!(has_source_corruption_hint("に入蟲ォ練ェ腕怜?"));

        assert!(is_mojibake_output("Ã¦Â¿â€¡Ã¥Â¡Ã¨Â£?"));
        assert!(is_mojibake_output("Ã¥Â¾?◆Ã£ÂÂ›?Ã¦■Ã£â€š?▲Ã£ÂÂ¨Ã¨Â¿Â·Ã£"));
        assert!(is_mojibake_output("Ã£â€š%Ã£ÂÂ“?Ã¨Â¡Â¤-Ã£ÂÂ¨Ã£â€š→Ã£ÂÂ?@"));
        assert!(is_mojibake_output(
            "Ã£Â??Ã£â€šÂ»Ã£Æ’Â¼Ã£Æ’Â©Ã¦Å“Â?Ã£Æ’Â­Ã£Æ’Å“■Ã£â€š?▲Ã£"
        ));

        // Normal manga text with decorative bullets or single redaction blocks must pass.
        assert!(!is_corrupted_source(
            "また、八人目が現れる条件のひとつは■心の有無とされる。"
        ));
        assert!(!is_corrupted_source(
            "■原作小説2巻が8/7発売!イッキ読み必至です。"
        ));
        assert!(!is_corrupted_source("◇ソロハイキングの最中…"));
        assert!(!is_corrupted_source("どうしたの?"));
        assert!(!is_corrupted_source("練馬区に行くの?"));

        // Valid accented Latin scripts must never be flagged as mojibake.
        assert!(!is_mojibake_output(
            "São Paulo café naïve résumé über — Oh! Hina-chan!"
        ));
        assert!(!is_mojibake_output("■Original novel Vol. 2 releases 8/7!"));
    }

    #[tokio::test]
    async fn corrupted_mojibake_bubbles_stay_untouched_and_unexpected_mojibake_retries()
    -> Result<()> {
        let corrupted = "練雁セ?◆練帳?ゆ■纏?▲練イ雲キ練」練濫".to_owned();
        let short_corrupted = "に入蟲ォ練ェ腕怜?".to_owned();
        let normal = "あ!姫奈ちゃん".to_owned();
        let texts = [corrupted.clone(), short_corrupted.clone(), normal];

        // First attempt returns CP1252 mojibake for the normal line too, forcing a retry;
        // second attempt returns clean English for the normal line while still garbling the corrupted lines.
        let mock = MockCompletionModel::from_turns([
            MockTurn::text(
                r#"{"01": "Ã¥Â¾?◆Ã£ÂÂ›?", "02": "Ã¦Â¿â€¡Ã¥Â¡Ã¨Â£?", "03": "Ã£ÂÂ‚!Ã¥Â§Â«Ã¥Â¥Âˆ"}"#,
            ),
            MockTurn::text(
                r#"{"01": "Ã¥Â¾?◆Ã£ÂÂ›?", "02": "Ã¦Â¿â€¡Ã¥Â¡Ã¨Â£?", "03": "Oh! Hina-chan!"}"#,
            ),
        ]);
        let (answer, _) = Turn::new(
            "Translate.".to_owned(),
            "en".to_owned(),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &mock.clone().erase())
        .await?;
        assert_eq!(
            answer,
            [corrupted, short_corrupted, "Oh! Hina-chan!".to_owned()]
        );
        assert_eq!(mock.requests().len(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn mid_stream_429_auto_retries_and_notifies_while_spent_quota_fails_immediately()
    -> Result<()> {
        let notices = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
        let recorded = std::sync::Arc::clone(&notices);
        let mock = MockCompletionModel::from_turns([
            MockTurn::provider_response_error(
                http::StatusCode::TOO_MANY_REQUESTS,
                r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"retryDelay":"1ms"}]}}"#,
                "req-429-1",
            ),
            MockTurn::provider_response_error(
                http::StatusCode::TOO_MANY_REQUESTS,
                r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"retryDelay":"1ms"}]}}"#,
                "req-429-2",
            ),
            MockTurn::text(r#"{"01": "Hello!"}"#),
        ]);
        let texts = ["こんにちは".to_owned()];
        let (answer, _) = koharu_llm::with_retry_observer(
            move |notice| recorded.lock().push(notice),
            Turn::new(
                "Translate.".to_owned(),
                "en".to_owned(),
                &texts,
                None,
                None,
                GenerationSettings::default(),
                SafetyFilter::Default,
            )
            .take(&mut Conversation::default(), &[], &mock.clone().erase()),
        )
        .await?;
        assert_eq!(answer, ["Hello!"]);
        assert_eq!(mock.requests().len(), 3);
        {
            let notices = notices.lock();
            assert_eq!(notices.len(), 2);
            assert_eq!(notices[0].attempt, 1);
            assert_eq!(notices[0].status, Some(429));
            assert!(notices[0].rate_limited);
            assert_eq!(notices[1].attempt, 2);
        }

        let quota_mock = MockCompletionModel::from_turns([MockTurn::provider_response_error(
            http::StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"insufficient_quota","message":"You exceeded your current quota."}}"#,
            "req-quota",
        )]);
        let err = Turn::new(
            "Translate.".to_owned(),
            "en".to_owned(),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(
            &mut Conversation::default(),
            &[],
            &quota_mock.clone().erase(),
        )
        .await
        .expect_err("spent quota must not retry");
        assert!(err.to_string().contains("insufficient_quota"), "{err:#}");
        assert_eq!(quota_mock.requests().len(), 1);
        Ok(())
    }
}

//! A page's turn of the conversation.

use std::io;

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use icu_locale::LocaleExpander;
use icu_locale_core::LanguageIdentifier;
use icu_properties::{CodePointMapData, props::Script};
use koharu_llm::{
    GenerationSettings, KOHARU, PromptError, SafetyFilter,
    rig::{
        completion::{
            GenerationOptions, Message, Reasoning, Usage,
            message::{DocumentSourceKind, Image, ImageMediaType, UserContent},
        },
        driver::DynModel,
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
    target: LanguageIdentifier,
    page: String,
    keys: Vec<String>,
    texts: Vec<String>,
    /// Number of texts belonging to each page in the turn, in page order.
    page_counts: Vec<usize>,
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
        target: LanguageIdentifier,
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
            page_counts: vec![texts.len()],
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
        target: LanguageIdentifier,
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
            page_counts: counts,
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
        if let Err(reason) = self.validate(&answer.translations) {
            // A provider can refuse inside valid JSON or echo source text when
            // earlier pages' history triggered a policy check.
            if !answer.sent.is_empty() {
                tracing::info!(
                    %reason,
                    "the answer was refused or untranslated; asking again without the history"
                );
                answer = self.ask(model, &message, &[]).await?;
                self.validate(&answer.translations).map_err(Failed)?;
            } else {
                return Err(Failed(reason).into());
            }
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
                map.insert("target_lang".to_owned(), json!(super::target_lang(&self.target)));
                Some(map)
            }
            _ => None,
        };
        let agent = koharu_llm::answers_with(
            model,
            schema(&self.keys)?,
            &self.generation,
            self.safety_filter,
            self.page_counts.len(),
            extra,
        )
        .preamble(&self.system)
        .options(options)
        .build();
        let request = async |Attempt { sent, temperature }: Attempt<'h>| {
            let history = sent.iter().flat_map(|it| it.messages.iter().cloned());
            let mut request = agent.prompt(message.clone()).history(history);
            if let Some(temperature) = temperature {
                request = request.temperature(temperature);
            }
            let response = request.await?;
            // rig holds the answer to the schema, so what's left to refuse is
            // a blank text.
            let translations = answers(&response.output(), &self.keys).map_err(|error| Missed {
                why: Some(Refusal::Blank),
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
    fn message(&self, model: &DynModel<Completion>) -> Message {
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

    /// Rejects answers where a model refused inside valid JSON (instead of
    /// stopping with a refusal reason) or left a page's non-target-script text
    /// untranslated.
    fn validate(&self, translations: &[String]) -> Result<()> {
        check_refusals(&self.texts, translations)?;
        check_untranslated(&self.target, &self.page_counts, &self.texts, translations)
    }
}

/// Fails if any translation is an in-band refusal placeholder or policy refusal
/// message rather than a translation of its source text.
fn check_refusals(sources: &[String], translations: &[String]) -> Result<()> {
    let normalized: Vec<(String, String)> = sources
        .iter()
        .zip(translations)
        .map(|(source, translation)| (normalize_ascii(source), normalize_ascii(translation)))
        .collect();
    for (index, (source, translation)) in normalized.iter().enumerate() {
        if is_bracketed_refusal(source, translation) || is_prose_refusal(source, translation) {
            bail!("the model refused to translate the page");
        }
        // A short refusal phrase like "I can't translate this." without policy
        // boilerplate is ambiguous once (a character could say it), but never
        // legitimate when repeated verbatim across distinct source blocks.
        if has_refusal_verb(translation)
            && !has_refusal_verb(source)
            && normalized
                .iter()
                .enumerate()
                .any(|(other, (other_src, other_tr))| {
                    other != index && other_tr == translation && other_src != source
                })
        {
            bail!("the model refused to translate the page");
        }
    }
    Ok(())
}

fn normalize_ascii(text: &str) -> String {
    text.trim()
        .chars()
        .map(|ch| match ch {
            '\u{2018}' | '\u{2019}' => '\'',
            ch => ch.to_ascii_lowercase(),
        })
        .collect()
}

fn is_bracketed_refusal(source: &str, translation: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "not translated",
        "untranslated",
        "translation declined",
        "translation refused",
        "translation omitted",
        "translation blocked",
        "cannot translate",
        "can't translate",
        "unable to translate",
        "explicit content",
        "content filtered",
        "content blocked",
        "content omitted",
        "content removed",
        "content policy",
        "refused:",
        "omitted:",
        "filtered:",
        "blocked:",
    ];
    let Some(rest) = translation.strip_prefix('[') else {
        return false;
    };
    let inner = rest.trim_end_matches([']', '.', ' ']).trim();
    PREFIXES
        .iter()
        .any(|prefix| inner.starts_with(prefix) && !source.contains(prefix))
}

fn has_refusal_verb(text: &str) -> bool {
    const VERBS: &[&str] = &[
        "can't translate",
        "cannot translate",
        "won't translate",
        "will not translate",
        "unable to translate",
        "refuse to translate",
        "decline to translate",
        "cannot assist with translating",
        "can't assist with translating",
        "cannot help translate",
        "can't help translate",
        "cannot fulfill this",
        "can't fulfill this",
        "unable to fulfill this",
        "cannot assist with this",
        "can't assist with this",
        "cannot comply with this",
        "can't comply with this",
        "cannot process this page",
        "can't process this page",
    ];
    VERBS.iter().any(|verb| text.contains(verb))
}

fn is_prose_refusal(source: &str, translation: &str) -> bool {
    const CONTEXT: &[&str] = &[
        "this page",
        "these pages",
        "other pages",
        "this manga",
        "different manga",
        "this image",
        "these images",
        "this content",
        "this request",
        "explicit",
        "sexual",
        "a minor",
        "be minors",
        "underage",
        "nsfw",
        "policy",
        "guidelines",
        "inappropriate",
        "harmful",
        "non-sexual",
        "glad to translate",
        "happy to translate",
        "glad to help",
        "happy to help",
        "won't produce it in",
    ];
    has_refusal_verb(translation)
        && !has_refusal_verb(source)
        && CONTEXT.iter().any(|cue| translation.contains(cue))
}

/// Fails if any page in the turn has foreign-script source text and at least
/// half of those blocks were returned verbatim or still wholly outside the
/// target's script. Blocks already in the target's script (such as `"THE END"`
/// or `"!?"` when targeting English) are unaffected.
fn check_untranslated(
    target: &LanguageIdentifier,
    page_counts: &[usize],
    sources: &[String],
    translations: &[String],
) -> Result<()> {
    let allowed = target_scripts(target);
    if allowed.is_empty() {
        return Ok(());
    }
    let scripts = CodePointMapData::<Script>::new();
    let mut offset = 0;
    for &count in page_counts {
        let end = offset + count;
        let mut foreign_total = 0usize;
        let mut foreign_untranslated = 0usize;
        for (source, translation) in sources[offset..end].iter().zip(&translations[offset..end]) {
            let (src_foreign, _) = script_presence(source, &allowed, scripts);
            if !src_foreign {
                continue;
            }
            foreign_total += 1;
            let unchanged = translation.trim() == source.trim();
            let (tr_foreign, tr_target) = script_presence(translation, &allowed, scripts);
            if unchanged || (tr_foreign && !tr_target) {
                foreign_untranslated += 1;
            }
        }
        if foreign_total > 0 && 2 * foreign_untranslated >= foreign_total {
            bail!("the model left {foreign_untranslated} of {foreign_total} texts untranslated");
        }
        offset = end;
    }
    Ok(())
}

/// Unicode character scripts used by `target`'s writing system, or empty when
/// CLDR doesn't assign one.
fn target_scripts(target: &LanguageIdentifier) -> Vec<Script> {
    let mut expanded = target.clone();
    LocaleExpander::new_extended().maximize(&mut expanded);
    let Some(script) = expanded.script else {
        return Vec::new();
    };
    match script.as_str() {
        "Jpan" => vec![Script::Han, Script::Hiragana, Script::Katakana],
        "Hans" | "Hant" | "Hani" => vec![Script::Han],
        "Kore" => vec![Script::Hangul, Script::Han],
        _ => match Script::from(script) {
            Script::Unknown => Vec::new(),
            single => vec![single],
        },
    }
}

/// Whether `text` contains letters outside `allowed` (`foreign`) and/or letters
/// inside `allowed` (`target`), ignoring script-neutral punctuation and digits.
fn script_presence(
    text: &str,
    allowed: &[Script],
    scripts: icu_properties::CodePointMapDataBorrowed<'_, Script>,
) -> (bool, bool) {
    let mut has_foreign = false;
    let mut has_target = false;
    for ch in text.chars() {
        let script = scripts.get(ch);
        if matches!(script, Script::Common | Script::Inherited | Script::Unknown) {
            continue;
        }
        if allowed.contains(&script) {
            has_target = true;
        } else {
            has_foreign = true;
        }
        if has_foreign && has_target {
            break;
        }
    }
    (has_foreign, has_target)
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
}

/// A request that got a page no translations.
struct Missed {
    /// Why, when it's the page's alone.
    why: Option<Refusal>,
    error: anyhow::Error,
}

impl From<PromptError> for Missed {
    fn from(error: PromptError) -> Self {
        let why = match &error {
            PromptError::Report(report) if report.refusal => Some(Refusal::Blocked),
            PromptError::Report(report) if report.is_context_overflow() => Some(Refusal::TooLong),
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
        Some(Refusal::CutOff | Refusal::Blank)
            if spec.is_some_and(|it| it.provider.vendor() == KOHARU) =>
        {
            [0.4, 0.8]
                .map(|temperature| Attempt {
                    sent: history,
                    temperature: Some(temperature),
                })
                .into()
        }
        // A hosted model samples, so it can fill every text the next time.
        Some(Refusal::Blank) => vec![after(history)],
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

/// An object with a string for each of `keys`. Every property is required,
/// so rig's rewrite toward strict mode leaves it as it is.
fn schema(keys: &[String]) -> Result<schemars::Schema> {
    let properties: Map<String, Value> = keys
        .iter()
        .map(|key| (key.clone(), json!({"type": "string"})))
        .collect();
    schemars::Schema::try_from(json!({
        "type": "object",
        "properties": properties,
        "required": keys,
        "additionalProperties": false,
    }))
    .context("the answer's schema isn't valid")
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

#[cfg(test)]
mod tests {
    use icu_locale_core::langid;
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
            langid!("en"),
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
            langid!("en"),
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
            langid!("en"),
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
    async fn in_band_refusal_fails_instead_of_committing_boilerplate() {
        let mock = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"01": "[Not translated: explicit content]", "02": "[Not translated: explicit content]"}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU).unwrap(), "mock"));
        let texts = [
            "我们为什么会做爱来着：？".to_owned(),
            "算了，就这样吧：".to_owned(),
        ];
        let err = Turn::new(
            "Translate.".to_owned(),
            langid!("en"),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &mock.erase())
        .await
        .unwrap_err();
        assert!(err.is::<Failed>(), "expected Failed, got {err:#}");

        let prose_mock = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"01": "I can't translate this page. It contains explicit sexual content, and the character appears to be a minor.", "02": "算了，就这样吧："}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU).unwrap(), "mock"));
        let err = Turn::new(
            "Translate.".to_owned(),
            langid!("en"),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &prose_mock.erase())
        .await
        .unwrap_err();
        assert!(err.is::<Failed>(), "expected Failed, got {err:#}");

        let repeated_mock = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"01": "I can't translate this.", "02": "I can't translate this."}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU).unwrap(), "mock"));
        let err = Turn::new(
            "Translate.".to_owned(),
            langid!("en"),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &repeated_mock.erase())
        .await
        .unwrap_err();
        assert!(err.is::<Failed>(), "expected Failed, got {err:#}");
    }

    #[tokio::test]
    async fn untranslated_foreign_script_echo_fails_while_target_script_passes() -> Result<()> {
        let echoed = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"01": "我们为什么会做爱来着：？", "02": "算了，就这样吧："}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let texts = [
            "我们为什么会做爱来着：？".to_owned(),
            "算了，就这样吧：".to_owned(),
        ];
        let err = Turn::new(
            "Translate.".to_owned(),
            langid!("en"),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &echoed.erase())
        .await
        .unwrap_err();
        assert!(err.is::<Failed>(), "expected Failed, got {err:#}");

        // Rewritten punctuation/Traditional Han still has no target-script letters.
        let still_han = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"01": "我們為什麼會做愛來著？", "02": "算了，就這樣吧"}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let err = Turn::new(
            "Translate.".to_owned(),
            langid!("en"),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &still_han.erase())
        .await
        .unwrap_err();
        assert!(err.is::<Failed>(), "expected Failed, got {err:#}");

        // Already in English / punctuation (cover or reaction page) stays allowed.
        let cover =
            MockCompletionModel::from_turns([MockTurn::text(r#"{"01": "THE END", "02": "!?"}"#)])
                .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let english = ["THE END".to_owned(), "!?".to_owned()];
        let (answer, _) = Turn::new(
            "Translate.".to_owned(),
            langid!("en"),
            &english,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &cover.erase())
        .await?;
        assert_eq!(answer, ["THE END", "!?"]);

        // Ordinary dialogue mentioning "I can't translate" without policy cues passes.
        let dialogue = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"01": "I can't translate this ancient scroll!", "02": "I can't hold back."}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let (answer, _) = Turn::new(
            "Translate.".to_owned(),
            langid!("en"),
            &texts,
            None,
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &dialogue.erase())
        .await?;
        assert_eq!(answer[0], "I can't translate this ancient scroll!");
        Ok(())
    }

    #[tokio::test]
    async fn batch_turn_fails_when_one_page_is_left_untranslated() -> Result<()> {
        let mock = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"p1_1": "Hello", "p1_2": "World", "p2_1": "我们为什么会做爱来着：？"}"#,
        )])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let p1 = ["こんにちは".to_owned(), "世界".to_owned()];
        let p2 = ["我们为什么会做爱来着：？".to_owned()];
        let err = Turn::new_batch(
            "Translate.".to_owned(),
            langid!("en"),
            &[(&p1, None), (&p2, None)],
            None,
            GenerationSettings::default(),
            SafetyFilter::Default,
        )
        .take(&mut Conversation::default(), &[], &mock.erase())
        .await
        .unwrap_err();
        assert!(err.is::<Failed>(), "expected Failed, got {err:#}");
        Ok(())
    }
}

//! A page's turn of the conversation.

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use koharu_llm::{
    KOHARU, PromptError,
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
use serde_json::{Map, Value, json};

use super::{Conversation, Exchange};
use crate::stages::Failed;

pub(super) struct Turn<'a> {
    system: String,
    /// The target, as [`super::target_lang`] writes it.
    target: String,
    page: String,
    keys: Vec<String>,
    texts: Vec<String>,
    /// One optional page image per page in the turn.
    images: Vec<Option<&'a str>>,
    batched: bool,
    reasoning: Option<Reasoning>,
}

impl<'a> Turn<'a> {
    pub(super) fn new(
        system: String,
        target: String,
        texts: &'a [String],
        image: Option<&'a str>,
        reasoning: Option<Reasoning>,
    ) -> Self {
        let keys = keys(texts.len());
        Self {
            system,
            target,
            page: numbered(&keys, texts),
            keys,
            texts: texts.to_vec(),
            images: vec![image],
            batched: false,
            reasoning,
        }
    }

    /// One turn carrying several pages together, keyed `pXX_YY` in page and
    /// reading order so every page's answer maps back unambiguously.
    pub(super) fn new_batch(
        system: String,
        target: String,
        pages: &[(&'a [String], Option<&'a str>)],
        reasoning: Option<Reasoning>,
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
            images,
            batched: true,
            reasoning,
        }
    }

    /// The page's translations, asked after as many exchanges of `history` as
    /// `conversation` finds room for.
    pub(super) async fn take(
        self,
        conversation: &mut Conversation,
        history: &[Exchange],
        model: &DynModel<Completion>,
    ) -> Result<Vec<String>> {
        let message = self.message(model);
        // What every request sends beside the history, as rig estimates it.
        let system = Message::System {
            content: self.system.clone(),
        };
        let asked = estimate_message_tokens(&system) + estimate_message_tokens(&message);
        let window = conversation.window(history, asked, model);
        let (mut translations, mut usage, mut sent) = self.ask(model, &message, window).await?;
        // A small model can answer a page with its answer to the page
        // before, word for word, as Index-Translate 2B did on one of 16
        // Blue Archive pages; without that answer to copy, it reads the page.
        if !self.batched && self.echoes(&translations, history.last()) {
            tracing::info!("the answer echoed the page before's; asking again without the history");
            (translations, usage, sent) = self.ask(model, &message, &[]).await?;
        }
        conversation.record(window, sent, asked, &usage);
        Ok(translations)
    }

    /// `message` asked after `history`, and again with each remedy for why it
    /// got no answer: its translations, the usage the provider counted for the
    /// request that got them, and the history that request sent.
    async fn ask<'h>(
        &self,
        model: &DynModel<Completion>,
        message: &Message,
        history: &'h [Exchange],
    ) -> Result<(Vec<String>, Usage, &'h [Exchange])> {
        let mut options = GenerationOptions::default();
        if let Some(reasoning) = self.reasoning {
            options = options.reasoning(reasoning);
        }
        let builder = koharu_llm::answers(model, schema(&self.keys)?)
            .preamble(&self.system)
            .options(options);
        // Koharu's own models get the target as their chat template's
        // `target_lang`, which PLaMo 3 Translate's reads; a hosted model would
        // refuse the parameter.
        let agent = match model.spec().map(|spec| spec.provider.vendor()) {
            Some(KOHARU) => builder.additional_params(json!({"target_lang": self.target})),
            _ => builder,
        }
        .build();
        let request = |exchanges: &[Exchange]| {
            let history = exchanges.iter().flat_map(|it| it.messages.iter().cloned());
            agent.prompt(message.clone()).history(history)
        };
        let mut sent = history;
        let mut answer = request(sent).await;
        let remedies = match &answer {
            Ok(_) => &[],
            Err(error) => remedies(error, model, sent),
        };
        for remedy in remedies {
            tracing::info!(?remedy, "asking the page again");
            answer = match remedy {
                Remedy::Alone => {
                    sent = &[];
                    request(sent).await
                }
                Remedy::Halved => {
                    sent = &sent[sent.len().div_ceil(2)..];
                    request(sent).await
                }
                Remedy::Warmer(temperature) => request(sent).temperature(*temperature).await,
            };
            if answer.is_ok() {
                break;
            }
        }
        let response = answer.map_err(failure)?;
        let translations = answers(&response.output(), &self.keys).map_err(Failed)?;
        // The first call's covers the system prompt, the history, and the
        // page; one asked again also read the first answer.
        let usage = response
            .completion_calls
            .first()
            .map_or_else(Usage::default, |call| call.usage);
        Ok((translations, usage, sent))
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
}

/// Why a page got no answer it can take, which is the page's alone: a request
/// that failed otherwise would fail for the next page too.
enum Refusal {
    /// The provider blocked the page, or its answer, for its content.
    Blocked,
    /// The page doesn't fit the model's window.
    TooLong,
    /// The answer was cut off.
    CutOff,
    /// The answer doesn't fit the page.
    Misfit,
}

impl Refusal {
    fn of(error: &PromptError) -> Option<Self> {
        match error {
            PromptError::Report(report) if report.refusal => Some(Self::Blocked),
            PromptError::Report(report) if report.is_context_overflow() => Some(Self::TooLong),
            // rig words an answer that was cut off as a cancelled run.
            PromptError::Cancelled { .. } => Some(Self::CutOff),
            PromptError::OutputSchemaMismatch { .. } => Some(Self::Misfit),
            _ => None,
        }
    }
}

/// How a page that got no answer is asked again.
#[derive(Debug)]
enum Remedy {
    /// Without the history.
    Alone,
    /// With the newer half of the history.
    Halved,
    /// At a temperature above the model's own.
    Warmer(f64),
}

/// How a page `error` left without an answer is asked again, in turn.
fn remedies(
    error: &PromptError,
    model: &DynModel<Completion>,
    history: &[Exchange],
) -> &'static [Remedy] {
    let spec = model.spec();
    match Refusal::of(error) {
        // A local model decodes greedily, and would answer the same way, such
        // as one that kept repeating itself. OpenAI's Whisper falls back so
        // (`decode_with_fallback`, whisper/transcribe.py at 86098128).
        Some(Refusal::CutOff) if spec.is_some_and(|it| it.provider.vendor() == KOHARU) => {
            &[Remedy::Warmer(0.4), Remedy::Warmer(0.8)]
        }
        _ if history.is_empty() => &[],
        // The history may be what's blocked.
        Some(Refusal::Blocked) => &[Remedy::Alone],
        Some(Refusal::TooLong) => &[Remedy::Halved],
        // A model that doesn't say its window cuts an answer off at its end.
        Some(Refusal::CutOff) if spec.is_none_or(|it| it.input_limit().is_none()) => {
            &[Remedy::Halved]
        }
        _ => &[],
    }
}

/// `error`, as its page's alone when the page was refused.
fn failure(error: PromptError) -> anyhow::Error {
    let refused = Refusal::of(&error).is_some();
    let error = match error {
        PromptError::Cancelled { reason, .. } => anyhow!(reason),
        error => error.into(),
    };
    match refused {
        true => Failed(error).into(),
        false => error,
    }
}

/// A key for each of `count` texts, numbered from 1 and padded to one width,
/// so they sort in reading order wherever an object's keys are sorted.
pub(super) fn keys(count: usize) -> Vec<String> {
    let width = count.to_string().len();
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

/// The page as a JSON object of `keys` to `texts`, a text a line, in order.
pub(super) fn numbered(keys: &[String], texts: &[String]) -> String {
    let lines = keys
        .iter()
        .zip(texts)
        .map(|(key, text)| format!("  {}: {}", json!(key), json!(text)))
        .collect::<Vec<_>>();
    format!("{{\n{}\n}}", lines.join(",\n"))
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
            MockTurn::text(r#"{"1": "Aaaaaa"#).with_finish_reason(FinishReason::Length),
            MockTurn::text(r#"{"1": "Argh!"}"#),
        ])
        .priced_as(ModelSpec::new(ProviderId::declare(KOHARU)?, "mock"));
        let texts = ["ぎゃああ".to_owned()];
        let answer = Turn::new("Translate.".to_owned(), "en".to_owned(), &texts, None, None)
            .take(&mut Conversation::default(), &[], &mock.clone().erase())
            .await?;
        assert_eq!(answer, ["Argh!"]);
        let requests = mock.requests();
        let temperatures: Vec<_> = requests.iter().map(|asked| asked.temperature).collect();
        assert_eq!(temperatures, [None, Some(0.4)]);
        Ok(())
    }

    #[test]
    fn keys_sort_in_reading_order() {
        let mut sorted = keys(12);
        sorted.sort();
        assert_eq!(sorted, keys(12));
        assert_eq!(keys(12)[0], "01");
    }

    #[test]
    fn an_answer_must_hold_every_text_and_no_other() {
        let keys = keys(2);
        assert_eq!(
            answers(r#"{"1": " One ", "2": "Two"}"#, &keys).expect("an answer"),
            ["One", "Two"]
        );
        assert!(answers(r#"{"1": "One"}"#, &keys).is_err());
        assert!(answers(r#"{"1": "One", "2": " "}"#, &keys).is_err());
        assert!(answers(r#"{"1": "One", "2": "Two", "3": "Three"}"#, &keys).is_err());
        assert!(answers("One, Two", &keys).is_err());
        let fenced = indoc! {r#"
            ```json
            {"1": "One", "2": "Two"}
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
        let answer = Turn::new_batch(
            "Translate.".to_owned(),
            "en".to_owned(),
            &[(&p1, None), (&p2, None)],
            None,
        )
        .take(&mut Conversation::default(), &[], &mock.erase())
        .await?;
        assert_eq!(answer, ["Hello", "World", "Bye"]);
        Ok(())
    }
}

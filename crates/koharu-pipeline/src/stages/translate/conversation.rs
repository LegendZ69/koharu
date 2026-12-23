//! A project's translation from one page to the next: the history its
//! earlier pages make, and how much of it the model has room for.

use std::{collections::HashMap, sync::Arc};

use icu_locale_core::LanguageIdentifier;
use koharu_llm::rig::{
    completion::{Message, Usage},
    driver::DynModel,
    operation::Completion,
};
use koharu_scene::{PageId, Project, ProjectId};
use rig_memory::estimate_tokens;
use tokio::sync::{Mutex, OwnedMutexGuard};

use super::{TranslatorConfig, model, turn};

/// A user message of the history and the model's answer to it: an earlier
/// page's texts that have a translation, and those translations as the project
/// has them now, so a fix the user made is what the model reads next.
pub(super) struct Exchange {
    page: PageId,
    pub(super) texts: Vec<String>,
    pub(super) translations: Vec<String>,
    /// The user message, the texts as a turn asks them, and the answer.
    pub(super) messages: [Message; 2],
    /// rig's estimate of the messages' tokens.
    tokens: u64,
}

/// An exchange for each page before `page`, in page order, with a translation
/// into `target`.
pub(super) fn history(
    project: &Project,
    page: PageId,
    target: &LanguageIdentifier,
) -> Vec<Exchange> {
    project
        .pages()
        .map(|before| before.id)
        .take_while(|&before| before != page)
        .filter_map(|before| {
            let (texts, translations): (Vec<_>, Vec<_>) = project
                .blocks(before)
                .ok()?
                .into_iter()
                .filter_map(|(_, block)| {
                    let translation = block.translation.as_ref()?;
                    // One typed where the model gave none is undetermined, and
                    // the user's own.
                    let language = &translation.language;
                    if language != target && *language != LanguageIdentifier::UNKNOWN {
                        return None;
                    }
                    let (text, translated) =
                        (block.source.content.text(), translation.content.text());
                    let blank = text.trim().is_empty() || translated.trim().is_empty();
                    (!blank).then_some((text, translated))
                })
                .unzip();
            if texts.is_empty() {
                return None;
            }
            let keys = turn::keys(texts.len());
            let messages = [
                Message::user(turn::numbered(&keys, &texts)),
                Message::assistant(turn::answer(&keys, &translations)),
            ];
            Some(Exchange {
                page: before,
                tokens: estimate_tokens(&messages),
                texts,
                translations,
                messages,
            })
        })
        .collect()
}

/// rig's estimate of `exchanges`' tokens.
fn tokens(exchanges: &[Exchange]) -> u64 {
    exchanges.iter().map(|it| it.tokens).sum()
}

/// What a project's translation keeps from one page to the next; its history
/// is the project's earlier pages, read again for each page.
#[derive(Default)]
pub(crate) struct Conversation {
    /// The earliest page the history sends, which moves on only when the
    /// model's window fills, so a local model reuses what it read last time.
    from: Option<PageId>,
    /// The tokens the provider counted for the last request, and rig's
    /// estimate of them, which undercounts Japanese and Chinese.
    counted: Option<(u64, u64)>,
    /// A hosted model, connected for its first page, and its reference.
    hosted: Option<(String, DynModel<Completion>)>,
}

impl Conversation {
    /// The hosted model `config` names, connected for its first page.
    pub(super) async fn hosted(
        &mut self,
        config: &TranslatorConfig,
    ) -> anyhow::Result<DynModel<Completion>> {
        if let Some((reference, model)) = &self.hosted
            && *reference == config.model
        {
            return Ok(model.clone());
        }
        let model = model::load(&config.model, config.vision).await?;
        self.hosted = Some((config.model.clone(), model.clone()));
        Ok(model)
    }

    /// Drops the cached hosted client so a subsequent retry reconnects with
    /// fresh credentials or provider state.
    pub(super) fn reset_hosted(&mut self) {
        self.hosted = None;
    }

    /// The newest of `history` to send beside what rig estimates at `asked`
    /// tokens: from where it started last time, while that leaves `model`'s
    /// reserve free; otherwise, or before anything was counted, as many exchanges
    /// as a compaction keeps of a conversation.
    pub(super) fn window<'h>(
        &self,
        history: &'h [Exchange],
        asked: u64,
        model: &DynModel<Completion>,
    ) -> &'h [Exchange] {
        let start = self
            .from
            .and_then(|from| history.iter().position(|it| it.page == from))
            .unwrap_or(0);
        let window = &history[start..];
        let Some(spec) = model.spec() else {
            return window;
        };
        let Some(limit) = spec.input_limit() else {
            return window;
        };
        let settings = koharu_llm::compaction(spec);
        let full = settings.should_compact(self.scaled(tokens(window) + asked), limit.into());
        if self.counted.is_some() && !full {
            return window;
        }
        (0..=window.len())
            .map(|start| &window[start..])
            .find(|newest| self.scaled(tokens(newest)) <= settings.keep_recent_tokens)
            .unwrap_or_default()
    }

    /// Records a request that sent `sent` of `window` beside what rig
    /// estimates at `asked` tokens, and the `usage` the provider counted. A
    /// window halved for room moves on; one left out for what it holds
    /// doesn't.
    pub(super) fn record(
        &mut self,
        window: &[Exchange],
        sent: &[Exchange],
        asked: u64,
        usage: &Usage,
    ) {
        self.from = sent.first().or(window.first()).map(|it| it.page);
        if let Some(counted) = usage.input_tokens {
            self.counted = Some((counted, (asked + tokens(sent)).max(1)));
        }
    }

    /// `estimate` as the provider counts, by how the last request's count
    /// compares with rig's estimate of it.
    fn scaled(&self, estimate: u64) -> u64 {
        match self.counted {
            Some((counted, estimated)) => estimate.saturating_mul(counted) / estimated,
            None => estimate,
        }
    }
}

/// Maximum concurrent hosted real-time translation tasks per project when
/// `[hardware].parallel_stages` is enabled.
pub(crate) const MAX_PARALLEL_TRANSLATE: usize = 3;

/// Each open project's translation conversation lane(s). With `limit = 1`
/// (upstream default), a project's pages go through slot 0 one at a time. When
/// parallel processing stages are enabled for a hosted real-time translator, up
/// to `MAX_PARALLEL_TRANSLATE` slots may run concurrently.
#[derive(Default)]
pub(crate) struct Conversations(HashMap<ProjectId, Vec<Arc<Mutex<Conversation>>>>);

impl Conversations {
    /// Whether all `limit` conversation slots for `project` are currently held.
    pub(crate) fn busy_with_limit(&self, project: ProjectId, limit: usize) -> bool {
        let limit = limit.max(1);
        let Some(slots) = self.0.get(&project) else {
            return false;
        };
        let checked = slots.len().min(limit);
        if checked < limit {
            return false;
        }
        slots[..checked]
            .iter()
            .all(|conversation| conversation.try_lock().is_err())
    }

    /// Acquires a free conversation slot for `project` within `limit`,
    /// creating new slots up to `limit` as needed; `None` while all are held.
    pub(crate) fn lock_with_limit(
        &mut self,
        project: ProjectId,
        limit: usize,
    ) -> Option<OwnedMutexGuard<Conversation>> {
        let limit = limit.max(1);
        let slots = self.0.entry(project).or_default();
        for conversation in slots.iter().take(limit) {
            if let Ok(guard) = Arc::clone(conversation).try_lock_owned() {
                return Some(guard);
            }
        }
        if slots.len() < limit {
            let fresh = Arc::new(Mutex::new(Conversation::default()));
            let guard = Arc::clone(&fresh)
                .try_lock_owned()
                .expect("fresh mutex is unlocked");
            slots.push(fresh);
            return Some(guard);
        }
        None
    }

    /// Forgets `project`'s conversation; a translation holding it drops it
    /// when it ends.
    pub(crate) fn close(&mut self, project: ProjectId) {
        self.0.remove(&project);
    }
}

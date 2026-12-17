//! A run: what it works on, and its graph of jobs, a page's stage each, with
//! an edge for what each needs: detection before the page's other stages,
//! recognition before translation, and each page's translation before the
//! next page's. A job is ready when nothing points at it, and a finished job
//! leaves the graph.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    sync::Arc,
};

use icu_locale_core::{LanguageIdentifier, langid};
use koharu_runtime::{Awake, keep_awake};
use koharu_scene::{Content, Hash, LayerId, Page, PageId, Project, ProjectId, Rect, Session};
use parking_lot::Mutex;
use petgraph::stable_graph::{NodeIndex, StableDiGraph};
use tokio_util::sync::CancellationToken;

use super::Mode;
use crate::{Error, PipelineConfig, Result, RunId, Stage, Target, stages::inpaint::AreaWork};

pub(crate) struct Run {
    pub(super) id: RunId,
    pub(super) mode: Mode,
    pub(super) session: Arc<Mutex<Session>>,
    pub(super) project: ProjectId,
    pub(super) config: Arc<PipelineConfig>,
    pub(super) area: Option<Arc<AreaWork>>,
    pub(super) region: Option<Rect>,
    pub(super) graph: StableDiGraph<Job, ()>,
    pub(super) cancel: CancellationToken,
    /// Non-recoverable failure of an isolated stage (such as `Translate`) whose
    /// remaining steps were dropped while independent stages kept running.
    pub(super) failure: Option<(PageId, Stage, String)>,
    _awake: Awake,
}

pub(super) struct Job {
    pub(super) page: PageId,
    /// The page's place in the run.
    pub(super) index: usize,
    pub(super) stage: Stage,
    pub(super) blocks: Option<Arc<[LayerId]>>,
    pub(super) running: bool,
}

/// One page in a [`Plan`]: its blocks (if limited) and the stages to run on it.
pub(crate) struct PagePlan {
    pub(super) page: PageId,
    pub(super) blocks: Option<Arc<[LayerId]>>,
    pub(super) stages: BTreeSet<Stage>,
}

/// What a run works on: its pages in order, each with the blocks it's
/// limited to and the stages it will execute.
pub(crate) struct Plan {
    mode: Mode,
    pages: Vec<PagePlan>,
    area: Option<Arc<AreaWork>>,
    region: Option<Rect>,
}

impl Plan {
    /// The page IDs in run order.
    pub(crate) fn page_ids(&self) -> Vec<PageId> {
        self.pages.iter().map(|entry| entry.page).collect()
    }

    /// Total `(page, stage)` steps in this plan.
    pub(crate) fn steps(&self) -> usize {
        self.pages.iter().map(|entry| entry.stages.len()).sum()
    }

    /// Stages present in at least one page of this plan, in pipeline order.
    pub(crate) fn stages(&self) -> Vec<Stage> {
        self.stage_steps().into_keys().collect()
    }

    /// Per-stage step counts across all pages in this plan.
    pub(crate) fn stage_steps(&self) -> BTreeMap<Stage, usize> {
        let mut counts = BTreeMap::new();
        for entry in &self.pages {
            for &stage in &entry.stages {
                *counts.entry(stage).or_insert(0) += 1;
            }
        }
        counts
    }

    /// What a run of `stages` on `target` works on, or why it can't run.
    #[cfg(test)]
    pub(crate) fn new(
        project: &Project,
        target: &Target,
        stages: &BTreeSet<Stage>,
    ) -> Result<Self> {
        Self::build(project, target, stages, None, false, &HashSet::new())
    }

    /// Like [`Plan::new`], skipping already-completed stages per page when
    /// `skip_completed` is true on a page/project target.
    pub(crate) fn for_run(
        project: &Project,
        target: &Target,
        stages: &BTreeSet<Stage>,
        config: &PipelineConfig,
        skip_completed: bool,
        detected_empty: &HashSet<(ProjectId, PageId, Hash)>,
    ) -> Result<Self> {
        Self::build(
            project,
            target,
            stages,
            Some(config),
            skip_completed,
            detected_empty,
        )
    }

    fn build(
        project: &Project,
        target: &Target,
        stages: &BTreeSet<Stage>,
        config: Option<&PipelineConfig>,
        skip_completed: bool,
        detected_empty: &HashSet<(ProjectId, PageId, Hash)>,
    ) -> Result<Self> {
        if stages.is_empty() {
            return Err(Error::invalid("a run needs a stage"));
        }
        let make_pages = |ids: Vec<PageId>| {
            let pages = ids
                .into_iter()
                .filter_map(|page| {
                    let chosen = if skip_completed && let Some(config) = config {
                        pending_stages(project, page, stages, config, detected_empty)
                    } else {
                        stages.clone()
                    };
                    (!chosen.is_empty()).then_some(PagePlan {
                        page,
                        blocks: None,
                        stages: chosen,
                    })
                })
                .collect();
            Self {
                mode: Mode::Batch,
                pages,
                area: None,
                region: None,
            }
        };
        Ok(match target {
            Target::Project => make_pages(project.pages().map(|page| page.id).collect()),
            Target::Pages(chosen) => {
                for page in chosen {
                    project.page(*page)?;
                }
                make_pages(
                    project
                        .pages()
                        .map(|page| page.id)
                        .filter(|page| chosen.contains(page))
                        .collect(),
                )
            }
            Target::Blocks(blocks) => {
                if stages.contains(&Stage::Detect) {
                    return Err(Error::invalid("detection doesn't run on blocks"));
                }
                let mut held = BTreeMap::<PageId, Vec<LayerId>>::new();
                for &block in blocks {
                    let page = match project.layer(block).map(|layer| &layer.content) {
                        Ok(Content::Block(_)) => project.parent(block)?.0.id,
                        _ => return Err(Error::invalid(format!("layer {block} isn't a block"))),
                    };
                    held.entry(page).or_default().push(block);
                }
                Self {
                    mode: Mode::Interactive,
                    pages: project
                        .pages()
                        .filter_map(|page| {
                            Some(PagePlan {
                                page: page.id,
                                blocks: Some(held.remove(&page.id)?.into()),
                                stages: stages.clone(),
                            })
                        })
                        .collect(),
                    area: None,
                    region: None,
                }
            }
            Target::Area {
                page,
                area,
                prompt,
                layer,
            } => {
                if stages.iter().ne([Stage::Inpaint].iter()) {
                    return Err(Error::invalid("an area takes inpainting only"));
                }
                project.page(*page)?;
                if area.pixels.len() != area.rect.width as usize * area.rect.height as usize {
                    return Err(Error::invalid(format!(
                        "the area has {} pixels for a {}×{} rectangle",
                        area.pixels.len(),
                        area.rect.width,
                        area.rect.height
                    )));
                }
                let prompt = prompt
                    .as_deref()
                    .map(str::trim)
                    .filter(|prompt| !prompt.is_empty());
                Self {
                    mode: Mode::Interactive,
                    pages: vec![PagePlan {
                        page: *page,
                        blocks: None,
                        stages: stages.clone(),
                    }],
                    area: Some(Arc::new(AreaWork {
                        area: area.clone(),
                        prompt: prompt.map(str::to_owned),
                        layer: *layer,
                    })),
                    region: None,
                }
            }
            Target::Region { page, rect } => {
                if stages.iter().ne([Stage::Detect].iter()) {
                    return Err(Error::invalid("a box takes detection only"));
                }
                project.page(*page)?;
                Self {
                    mode: Mode::Interactive,
                    pages: vec![PagePlan {
                        page: *page,
                        blocks: None,
                        stages: stages.clone(),
                    }],
                    area: None,
                    region: Some(*rect),
                }
            }
        })
    }
}

/// The subset of `requested` stages that still need to run on `page_id`.
fn pending_stages(
    project: &Project,
    page_id: PageId,
    requested: &BTreeSet<Stage>,
    config: &PipelineConfig,
    detected_empty: &HashSet<(ProjectId, PageId, Hash)>,
) -> BTreeSet<Stage> {
    let Ok(page) = project.page(page_id) else {
        return BTreeSet::new();
    };
    let mut pending = BTreeSet::new();
    if requested.contains(&Stage::Detect)
        && page.background.is_some()
        && !page_detected(project, page, detected_empty)
    {
        pending.insert(Stage::Detect);
    }
    let will_detect = pending.contains(&Stage::Detect);
    let unlocked_blocks: Vec<_> = if will_detect {
        Vec::new()
    } else {
        project
            .blocks(page_id)
            .unwrap_or_default()
            .into_iter()
            .filter(|(id, _)| project.locked_at(*id).is_none())
            .collect()
    };

    if requested.contains(&Stage::Recognize)
        && (will_detect
            || unlocked_blocks.iter().any(|(id, block)| {
                block.source.bounds().is_some()
                    && !has_c2pa(project, *id, "ocr")
                    && block.source.content.text().trim().is_empty()
            }))
    {
        pending.insert(Stage::Recognize);
    }
    let will_recognize = pending.contains(&Stage::Recognize);

    if requested.contains(&Stage::Inpaint)
        && page.background.is_some()
        && (will_detect
            || unlocked_blocks.iter().any(|(id, block)| {
                !block.cleanup.locked
                    && project.has_tiles(block.mask.id)
                    && !has_c2pa(project, *id, "inpainting")
                    && !project.has_tiles(block.cleanup.id)
            }))
    {
        pending.insert(Stage::Inpaint);
    }

    if requested.contains(&Stage::Translate)
        && (will_detect
            || will_recognize
            || unlocked_blocks.iter().any(|(id, block)| {
                !block.source.content.text().trim().is_empty()
                    && !block_translated_for(project, *id, block, &config.translator.target)
            }))
    {
        pending.insert(Stage::Translate);
    }

    pending
}

fn page_detected(
    project: &Project,
    page: &Page,
    detected_empty: &HashSet<(ProjectId, PageId, Hash)>,
) -> bool {
    if page
        .background
        .is_some_and(|bg| detected_empty.contains(&(project.id(), page.id, bg.file)))
    {
        return true;
    }
    project.layers_of(page.id).is_ok_and(|layers| {
        layers.iter().any(|layer| {
            matches!(
                layer.content,
                Content::Panel(_) | Content::Balloon(_) | Content::Block(_)
            ) || layer
                .attributes
                .get("c2pa")
                .and_then(|c2pa| c2pa.get("detection"))
                .is_some()
        })
    })
}

fn has_c2pa(project: &Project, layer: LayerId, key: &str) -> bool {
    project.layer(layer).ok().is_some_and(|layer| {
        layer
            .attributes
            .get("c2pa")
            .and_then(|c2pa| c2pa.get(key))
            .is_some()
    })
}

fn block_translated_for(
    project: &Project,
    id: LayerId,
    block: &koharu_scene::Block,
    target: &LanguageIdentifier,
) -> bool {
    if block.translation.as_ref().is_some_and(|text| {
        !text.content.text().trim().is_empty()
            && (text.language == langid!("und") || text.language == *target)
    }) {
        return true;
    }
    project.layer(id).ok().is_some_and(|layer| {
        layer
            .attributes
            .get("c2pa")
            .and_then(|c2pa| c2pa.get("translation"))
            .and_then(|action| action.get("parameters"))
            .and_then(|params| params.get("targetLanguage"))
            .and_then(serde_json::Value::as_str)
            .and_then(|tag| LanguageIdentifier::try_from_str(tag).ok())
            .is_some_and(|lang| lang == *target)
    })
}

impl Run {
    pub(crate) fn new(
        id: RunId,
        session: Arc<Mutex<Session>>,
        project: ProjectId,
        config: PipelineConfig,
        plan: Plan,
    ) -> Self {
        let mut graph = StableDiGraph::new();
        let mut translated = None;
        for (index, entry) in plan.pages.into_iter().enumerate() {
            let jobs: BTreeMap<Stage, NodeIndex> = entry
                .stages
                .iter()
                .map(|&stage| {
                    let job = Job {
                        page: entry.page,
                        index,
                        stage,
                        blocks: entry.blocks.clone(),
                        running: false,
                    };
                    (stage, graph.add_node(job))
                })
                .collect();
            if let Some(&detect) = jobs.get(&Stage::Detect) {
                for (_, &job) in jobs.range(Stage::Recognize..) {
                    graph.add_edge(detect, job, ());
                }
            }
            if let Some(&translate) = jobs.get(&Stage::Translate) {
                if let Some(&recognize) = jobs.get(&Stage::Recognize) {
                    graph.add_edge(recognize, translate, ());
                }
                if let Some(before) = translated.replace(translate) {
                    graph.add_edge(before, translate, ());
                }
            }
        }
        Self {
            id,
            mode: plan.mode,
            session,
            project,
            config: Arc::new(config),
            area: plan.area,
            region: plan.region,
            graph,
            cancel: CancellationToken::new(),
            failure: None,
            _awake: keep_awake(),
        }
    }
}

#[cfg(test)]
mod tests {
    use koharu_scene::{Created, Edit, Rect};
    use petgraph::Direction::Incoming;
    use serde_json::json;

    use super::*;
    use crate::Area;

    /// A project of two pages, the second holding one block, in a folder
    /// removed with it.
    fn project() -> anyhow::Result<(tempfile::TempDir, Session, PageId, LayerId)> {
        let dir = tempfile::tempdir()?;
        let mut session =
            Session::create(dir.path().join("test.khr"), koharu_scene::Meta::default())?;
        let ops = [
            json!({"op": "add_page", "index": 0, "size": {"width": 100, "height": 100}}),
            json!({"op": "add_page", "id": "$p", "index": 1, "size": {"width": 100, "height": 100}}),
            json!({"op": "add_layer", "page": "$p", "index": 0, "layer": {"kind": "block", "source": {}}}),
        ];
        let change = session.apply(Edit {
            label: "test".to_owned(),
            ops: ops
                .into_iter()
                .map(serde_json::from_value)
                .collect::<Result<_, _>>()?,
        })?;
        let Some(Created::Layer { id: block, .. }) = change.created.get(2).cloned() else {
            anyhow::bail!("no block");
        };
        let page = session
            .project()
            .pages()
            .nth(1)
            .map(|page| page.id)
            .expect("a page");
        Ok((dir, session, page, block))
    }

    fn stages(stages: &[Stage]) -> BTreeSet<Stage> {
        stages.iter().copied().collect()
    }

    #[test]
    fn a_target_refuses_stages_that_dont_run_on_it() -> anyhow::Result<()> {
        let (_dir, session, page, block) = project()?;
        let project = session.project();
        let blocks = Target::Blocks(vec![block]);
        assert!(Plan::new(&project, &blocks, &stages(&[Stage::Detect])).is_err());
        let found = Plan::new(&project, &blocks, &stages(&[Stage::Recognize]))?;
        assert_eq!(found.pages.len(), 1);
        assert_eq!(found.pages[0].page, page);

        let area = Target::Area {
            page,
            area: Area {
                rect: Rect {
                    x: 0,
                    y: 0,
                    width: 2,
                    height: 1,
                },
                pixels: vec![255, 0],
            },
            prompt: None,
            layer: None,
        };
        assert!(Plan::new(&project, &area, &stages(&[Stage::Translate])).is_err());
        assert!(Plan::new(&project, &area, &stages(&[Stage::Inpaint])).is_ok());

        let rect = Rect {
            x: 0,
            y: 0,
            width: 2,
            height: 1,
        };
        let region = Target::Region { page, rect };
        let plan = |chosen: &[Stage]| Plan::new(&project, &region, &stages(chosen));
        assert!(plan(&[Stage::Detect, Stage::Translate]).is_err());
        assert_eq!(plan(&[Stage::Detect])?.pages.len(), 1);
        Ok(())
    }

    /// The ready jobs' pages and stages, as the scheduler sees them.
    fn ready(run: &Run) -> Vec<(usize, Stage)> {
        let mut ready: Vec<(usize, Stage)> = run
            .graph
            .externals(Incoming)
            .map(|job| (run.graph[job].index, run.graph[job].stage))
            .collect();
        ready.sort();
        ready
    }

    fn finish(run: &mut Run, index: usize, stage: Stage) {
        let job = run
            .graph
            .node_indices()
            .find(|&job| run.graph[job].index == index && run.graph[job].stage == stage)
            .expect("the job");
        run.graph.remove_node(job);
    }

    #[test]
    fn a_page_waits_for_detection_and_translation_for_the_page_before() -> anyhow::Result<()> {
        let (_dir, session, ..) = project()?;
        let project = session.project();
        let stages = stages(&[Stage::Detect, Stage::Recognize, Stage::Translate]);
        let plan = Plan::new(&project, &Target::Project, &stages)?;
        let mut run = Run::new(
            RunId(0),
            Arc::new(Mutex::new(session)),
            project.id(),
            PipelineConfig::default(),
            plan,
        );
        assert_eq!(ready(&run), [(0, Stage::Detect), (1, Stage::Detect)]);
        finish(&mut run, 1, Stage::Detect);
        finish(&mut run, 1, Stage::Recognize);
        assert_eq!(ready(&run), [(0, Stage::Detect)]);
        finish(&mut run, 0, Stage::Detect);
        finish(&mut run, 0, Stage::Recognize);
        assert_eq!(ready(&run), [(0, Stage::Translate)]);
        finish(&mut run, 0, Stage::Translate);
        assert_eq!(ready(&run), [(1, Stage::Translate)]);
        Ok(())
    }

    #[test]
    fn inpaint_runs_after_detect_without_waiting_for_recognize_or_translate() -> anyhow::Result<()>
    {
        let (_dir, session, ..) = project()?;
        let session = Arc::new(Mutex::new(session));
        let project = session.lock().project();

        let full = stages(&[
            Stage::Detect,
            Stage::Recognize,
            Stage::Inpaint,
            Stage::Translate,
        ]);
        let plan = Plan::new(&project, &Target::Project, &full)?;
        let mut run = Run::new(
            RunId(0),
            Arc::clone(&session),
            project.id(),
            PipelineConfig::default(),
            plan,
        );
        finish(&mut run, 0, Stage::Detect);
        assert_eq!(
            ready(&run),
            [
                (0, Stage::Recognize),
                (0, Stage::Inpaint),
                (1, Stage::Detect)
            ]
        );
        // Translate starts once Recognize finishes even while Inpaint is still pending.
        finish(&mut run, 0, Stage::Recognize);
        assert_eq!(
            ready(&run),
            [
                (0, Stage::Inpaint),
                (0, Stage::Translate),
                (1, Stage::Detect)
            ]
        );
        // Page 1's Recognize and Inpaint unlock right after Detect(1) without waiting for Translate(0).
        finish(&mut run, 1, Stage::Detect);
        assert_eq!(
            ready(&run),
            [
                (0, Stage::Inpaint),
                (0, Stage::Translate),
                (1, Stage::Recognize),
                (1, Stage::Inpaint),
            ]
        );
        Ok(())
    }

    #[test]
    fn skip_completed_skips_done_stages_and_schedules_remaining_in_parallel() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let mut session =
            Session::create(dir.path().join("skip.khr"), koharu_scene::Meta::default())?;
        session.apply(Edit {
            label: "setup".to_owned(),
            ops: serde_json::from_value(json!([
                // Page 0: no layers, will be marked detected_empty -> all 4 stages skipped.
                {"op": "add_page", "id": "$p0", "index": 0, "size": {"width": 100, "height": 100}},
                // Page 1: detected + recognized + translated to en, no mask tiles -> all 4 skipped.
                {"op": "add_page", "id": "$p1", "index": 1, "size": {"width": 100, "height": 100}},
                {"op": "add_layer", "page": "$p1", "index": 0, "layer": {
                    "kind": "block",
                    "source": {"content": "猫", "language": "ja"},
                    "translation": {"content": "Cat", "language": "en"}
                }},
                // Page 2: detected + recognized, NOT translated -> only Translate pending.
                {"op": "add_page", "id": "$p2", "index": 2, "size": {"width": 100, "height": 100}},
                {"op": "add_layer", "page": "$p2", "index": 0, "layer": {
                    "kind": "block",
                    "source": {"content": "犬", "language": "ja"}
                }},
            ]))?,
        })?;
        let page_ids: Vec<PageId> = session.project().pages().map(|p| p.id).collect();
        let (p0, p1, p2) = (page_ids[0], page_ids[1], page_ids[2]);
        // Use a panel on p0 to represent an already-detected textless page (has panel, 0 blocks).
        session.apply(Edit {
            label: "panel".to_owned(),
            ops: serde_json::from_value(json!([
                {"op": "add_layer", "page": p0, "index": 0, "layer": {
                    "kind": "panel",
                    "outline": "M0 0 L10 0 L10 10 L0 10 Z"
                }},
            ]))?,
        })?;

        let project = session.project();
        let full = stages(&[
            Stage::Detect,
            Stage::Recognize,
            Stage::Inpaint,
            Stage::Translate,
        ]);
        let config = PipelineConfig::default();
        let empty = HashSet::new();

        // Only p2 needs Translate; p0 (textless detected) and p1 (fully translated) are skipped; p3 (raw) needs full pipeline.
        let plan = Plan::for_run(
            &project,
            &Target::Pages(vec![p0, p1, p2]),
            &full,
            &config,
            true,
            &empty,
        )?;
        assert_eq!(plan.pages.len(), 1);
        assert_eq!(plan.pages[0].page, p2);
        assert_eq!(plan.pages[0].stages, stages(&[Stage::Translate]));
        assert_eq!(plan.steps(), 1);

        // When targeting only already-complete pages, the plan is empty (0 steps).
        let already_done = Plan::for_run(
            &project,
            &Target::Pages(vec![p0, p1]),
            &full,
            &config,
            true,
            &empty,
        )?;
        assert!(already_done.pages.is_empty());
        assert_eq!(already_done.steps(), 0);

        // Changing target language re-schedules Translate on p1.
        let mut zh_config = PipelineConfig::default();
        zh_config.translator.target = "zh-CN".parse()?;
        let retranslate = Plan::for_run(
            &project,
            &Target::Pages(vec![p1]),
            &full,
            &zh_config,
            true,
            &empty,
        )?;
        assert_eq!(retranslate.pages.len(), 1);
        assert_eq!(retranslate.pages[0].page, p1);
        assert_eq!(retranslate.pages[0].stages, stages(&[Stage::Translate]));
        Ok(())
    }
}

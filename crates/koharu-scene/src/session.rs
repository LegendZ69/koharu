//! The session: the open project, its file, and its undo history. Every
//! committed edit is durable, so there's no save.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use tokio::sync::broadcast;

use crate::{
    Change, Edit, Error, Hash, History, LayerId, Meta, PageId, Project, ProjectId, Rect, Result,
    Revision, Tiles, change, edit,
    history::{ProjectDigest, StepDiff},
    project::Picture,
    store::{LoadedStep, ProjectFileStats, Store, compute_project_stats},
    tiles,
};

/// A project file's extension, without the dot.
pub const EXTENSION: &str = "khr";

/// How many steps history keeps before it drops the oldest, Photoshop's
/// History panel default.
const STEPS: usize = 20;

/// How many changes a slow listener can fall behind by.
const CHANGES: usize = 256;

/// One open project, holding the file's lock until it's dropped.
pub struct Session {
    store: Store,
    path: PathBuf,
    project: Project,
    digest: ProjectDigest,
    revision: Revision,
    undo: Vec<Step>,
    redo: Vec<Step>,
    detected_empty: HashMap<PageId, (Hash, Option<Rect>)>,
    changes: broadcast::Sender<Change>,
}

/// A project to go back to: the one before an edit, on the undo stack, or the
/// one after it, on the redo stack.
struct Step {
    seq: i64,
    label: String,
    project: Project,
    revision: Revision,
}

impl Session {
    /// A new project holding `meta`, as Preferences' styles, which an
    /// InDesign document takes from the styles made with none open.
    pub fn create(path: impl AsRef<Path>, meta: Meta) -> Result<Self> {
        let path = path.as_ref();
        let (store, project) = Store::create(path, meta)?;
        let digest = ProjectDigest::of(&project);
        Ok(Self::assemble(
            store,
            path,
            project,
            digest,
            Vec::new(),
            Vec::new(),
            HashMap::new(),
        ))
    }

    /// The project at `path`. A file from before a project held its own
    /// styles takes `meta`'s, as it drew with Preferences' then, and keeps
    /// them from its first write.
    pub fn open(path: impl AsRef<Path>, meta: Meta) -> Result<Self> {
        let path = path.as_ref();
        let (store, opened) = Store::open(path, meta)?;
        let to_steps = |steps: Vec<LoadedStep>| {
            steps
                .into_iter()
                .map(|step| Step {
                    seq: step.seq,
                    label: step.label,
                    project: step.project,
                    revision: Revision::new(),
                })
                .collect()
        };
        Ok(Self::assemble(
            store,
            path,
            opened.project,
            opened.digest,
            to_steps(opened.undo),
            to_steps(opened.redo),
            opened.detected_empty,
        ))
    }

    /// Deletes the project file at `path`, which no session may hold, with
    /// the journals SQLite left beside it.
    pub fn remove(path: impl AsRef<Path>) -> Result<()> {
        Store::remove(path.as_ref())
    }

    /// Renames a closed project file at `from` to `to`, with any SQLite
    /// journals beside it.
    pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> Result<()> {
        Store::rename(from.as_ref(), to.as_ref())
    }

    /// Duplicates a closed project file at `from` to `to` with a fresh
    /// `ProjectId`.
    pub fn duplicate(from: impl AsRef<Path>, to: impl AsRef<Path>) -> Result<()> {
        Store::duplicate(from.as_ref(), to.as_ref())
    }

    /// Reads lightweight page/translation/export statistics from a closed
    /// project file without loading tiles or blobs.
    pub fn inspect(path: impl AsRef<Path>) -> Result<ProjectFileStats> {
        Store::inspect_file(path.as_ref())
    }

    fn assemble(
        store: Store,
        path: &Path,
        project: Project,
        digest: ProjectDigest,
        undo: Vec<Step>,
        redo: Vec<Step>,
        detected_empty: HashMap<PageId, (Hash, Option<Rect>)>,
    ) -> Self {
        Self {
            store,
            path: path.to_owned(),
            project,
            digest,
            revision: Revision::new(),
            undo,
            redo,
            detected_empty,
            changes: broadcast::channel(CHANGES).0,
        }
    }

    /// Every change from now on, whichever writer made it: each edit that
    /// changed the project, undo, and redo, as Figma's `documentchange`
    /// tells a plugin.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<Change> {
        self.changes.subscribe()
    }

    #[must_use]
    pub fn id(&self) -> ProjectId {
        self.project.id
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Moves this open session's project file to `to`, keeping the session,
    /// undo/redo history, and change subscribers intact.
    pub fn move_to(&mut self, to: impl AsRef<Path>) -> Result<()> {
        let to = to.as_ref();
        self.store.move_to(&self.path, to)?;
        self.path = to.to_owned();
        Ok(())
    }

    /// The file's format version.
    pub(crate) fn version(&self) -> Result<String> {
        self.store.version()
    }

    /// The project as it is now, in O(1). It takes no lock and stays as it is
    /// while edits go on.
    #[must_use]
    pub fn project(&self) -> Project {
        self.project.clone()
    }

    /// Lasts as long as this session: equal revisions are the same document.
    #[must_use]
    pub fn revision(&self) -> Revision {
        self.revision.clone()
    }

    #[must_use]
    pub fn history(&self) -> History {
        History {
            steps: self
                .undo
                .iter()
                .chain(self.redo.iter().rev())
                .map(|step| step.label.clone())
                .collect(),
            current: self.undo.len(),
        }
    }

    /// Clears the in-memory and persisted undo/redo history stacks.
    pub fn clear_history(&mut self) -> Result<()> {
        self.store.clear_history()?;
        self.undo.clear();
        self.redo.clear();
        Ok(())
    }

    /// Records the current timestamp as the project's last export time.
    pub fn mark_exported(&mut self) -> Result<i64> {
        self.store.mark_exported()
    }

    /// Pages whose scan completed full-page detection with zero layout layers.
    #[must_use]
    pub fn detected_empty(&self) -> &HashMap<PageId, (Hash, Option<Rect>)> {
        &self.detected_empty
    }

    /// Persists or clears a page's empty-detection signature so project-wide
    /// runs skip already-scanned blank/textless pages even after reopening.
    pub fn set_detected_empty(
        &mut self,
        page: PageId,
        background: Option<(Hash, Option<Rect>)>,
    ) -> Result<()> {
        self.store.set_detected_empty(page, background)?;
        match background {
            Some(sig) => {
                self.detected_empty.insert(page, sig);
            }
            None => {
                self.detected_empty.remove(&page);
            }
        }
        Ok(())
    }

    /// Computes lightweight page/translation/export statistics from this open session.
    pub fn stats(&self) -> Result<ProjectFileStats> {
        let exported_at_ms = self.store.exported_at_ms()?;
        Ok(compute_project_stats(&self.project, exported_at_ms))
    }

    /// Runs `edit` as one undo step. If it fails, nothing changes.
    pub fn apply(&mut self, edit: Edit) -> Result<Change> {
        let tx = self.store.begin()?;
        let (next, created) = edit::run(&self.project, &edit, &tx)?;
        tx.write_diff(&self.project, &next)?;
        let changed = next != self.project;
        let persisted = if changed {
            let diff = StepDiff::between(&self.project, &next);
            let mut next_digest = self.digest.clone();
            next_digest.update(&self.project, &next);
            let current_seq = self.undo.last().map_or(0, |step| step.seq);
            let next_seq = current_seq + 1;
            let evict_seq = (self.undo.len() >= STEPS).then(|| self.undo[0].seq);
            tx.push_history_step(
                current_seq,
                next_seq,
                &edit.label,
                &diff,
                evict_seq,
                &next_digest.hash(),
            )?;
            Some((next_seq, next_digest))
        } else {
            None
        };
        // An edit that changes nothing still commits, so a file it added is
        // kept, but it adds no undo step.
        tx.commit()?;
        let (pages, layers) = change::changed(&self.project, &next);
        if let Some((next_seq, next_digest)) = persisted {
            let before = std::mem::replace(&mut self.project, next);
            self.digest = next_digest;
            self.undo.push(Step {
                seq: next_seq,
                label: edit.label,
                project: before,
                revision: std::mem::replace(&mut self.revision, Revision::new()),
            });
            if self.undo.len() > STEPS {
                self.undo.remove(0);
            }
            self.redo.clear();
        }
        let change = Change {
            revision: self.revision(),
            created,
            pages,
            layers,
            history: self.history(),
        };
        if changed {
            // No one listening isn't a failure.
            let _ = self.changes.send(change.clone());
        }
        Ok(change)
    }

    /// The picture `layer` owns: a raster's or a mask's, or a block's mask's
    /// or clean-up's.
    fn picture(&self, layer: LayerId) -> Result<Picture> {
        self.project
            .picture(layer)
            .ok_or_else(|| match self.project.index.contains_key(&layer) {
                true => Error::Rejected(format!("layer {layer} has no pixels")),
                false => Error::NotFound(format!("layer {layer}")),
            })
    }

    /// A picture's tiles overlapping `rect`, or all of them. The lock is held
    /// only to read bytes, because decoding fans out on rayon, whose threads
    /// may be waiting for it.
    pub fn tiles(&self, layer: LayerId, rect: Option<Rect>) -> Result<Tiles> {
        let Picture { format, offset, .. } = self.picture(layer)?;
        let range = match rect {
            Some(rect) => match tiles::covered(rect) {
                Some(range) => Some(range),
                None => {
                    return Ok(Tiles {
                        offset,
                        format,
                        tiles: Vec::new(),
                    });
                }
            },
            None => None,
        };
        let wanted: Vec<(&(i32, i32), &Hash)> = self
            .project
            .tiles(layer)
            .into_iter()
            .flatten()
            .filter(|((x, y), _)| {
                range.is_none_or(|((x0, x1), (y0, y1))| {
                    (x0..=x1).contains(&i64::from(*x)) && (y0..=y1).contains(&i64::from(*y))
                })
            })
            .collect();
        let bytes = self.store.blobs(wanted.iter().map(|(_, hash)| *hash))?;
        let stored: Vec<_> = wanted
            .iter()
            .zip(bytes)
            .map(|(((x, y), _), bytes)| (*x, *y, bytes))
            .collect();
        Ok(Tiles {
            offset,
            format,
            tiles: tiles::decode(&stored, format)?,
        })
    }

    /// A picture's pixels over `rect`, in its own coordinates and format, row
    /// by row, and zero where it has no tiles: what `write_pixels` wrote.
    pub fn pixels(&self, layer: LayerId, rect: Rect) -> Result<Vec<u8>> {
        let Tiles {
            format,
            tiles: stored,
            ..
        } = self.tiles(layer, Some(rect))?;
        let bytes = tiles::bytes_per_pixel(format);
        let width = rect.width as usize;
        let mut pixels = vec![0; width * rect.height as usize * bytes];
        let (left, top) = (i64::from(rect.x), i64::from(rect.y));
        let (right, bottom) = (left + i64::from(rect.width), top + i64::from(rect.height));
        for tile in stored {
            let (x, y) = (
                i64::from(tile.x) * tiles::SIZE,
                i64::from(tile.y) * tiles::SIZE,
            );
            let (x0, x1) = (x.max(left), (x + tiles::SIZE).min(right));
            let length = (x1 - x0) as usize * bytes;
            for row in y.max(top)..(y + tiles::SIZE).min(bottom) {
                let from = ((row - y) * tiles::SIZE + x0 - x) as usize * bytes;
                let to = ((row - top) as usize * width + (x0 - left) as usize) * bytes;
                pixels[to..to + length].copy_from_slice(&tile.pixels[from..from + length]);
            }
        }
        Ok(pixels)
    }

    /// A hash of a picture's tiles, which changes whenever its pixels do,
    /// taken without reading them.
    pub fn tiles_hash(&self, layer: LayerId) -> Result<Hash> {
        self.picture(layer)?;
        let mut hasher = blake3::Hasher::new();
        for ((x, y), hash) in self.project.tiles(layer).into_iter().flatten() {
            hasher.update(&x.to_le_bytes());
            hasher.update(&y.to_le_bytes());
            hasher.update(hash.as_bytes());
        }
        Ok(hasher.finalize().into())
    }

    /// An imported file's bytes.
    pub fn file(&self, hash: &Hash) -> Result<Vec<u8>> {
        let mut bytes = self.store.blobs([hash])?;
        Ok(bytes.pop().expect("one hash reads one blob"))
    }

    pub fn undo(&mut self) -> Result<Option<Change>> {
        match self.undo.len() {
            0 => Ok(None),
            current => self.go_to(current - 1),
        }
    }

    pub fn redo(&mut self) -> Result<Option<Change>> {
        match self.redo.is_empty() {
            true => Ok(None),
            false => self.go_to(self.undo.len() + 1),
        }
    }

    /// Goes to the project as it was after `step` of the history's steps, 0
    /// being as it opened, as selecting a state in Photoshop's History panel
    /// does. Every step between is undone or redone in one write, which can't
    /// conflict: the file holds the current project, whatever it was.
    pub fn go_to(&mut self, step: usize) -> Result<Option<Change>> {
        let current = self.undo.len();
        let total = current + self.redo.len();
        if step > total {
            return Err(Error::Rejected(format!(
                "step {step} is past the last of {total}"
            )));
        }
        if step == current {
            return Ok(None);
        }
        let target = match step < current {
            true => &self.undo[step].project,
            false => &self.redo[total - step].project,
        };
        let target_seq = if step == 0 {
            0
        } else if step < current {
            self.undo[step - 1].seq
        } else {
            self.redo[total - step].seq
        };
        let mut next_digest = self.digest.clone();
        next_digest.update(&self.project, target);
        let tx = self.store.begin()?;
        tx.write_diff(&self.project, target)?;
        tx.set_history_cursor(target_seq, &next_digest.hash())?;
        tx.commit()?;
        self.digest = next_digest;
        let before = self.project.clone();
        while self.undo.len() > step {
            shift(
                &mut self.project,
                &mut self.revision,
                &mut self.undo,
                &mut self.redo,
            );
        }
        while self.undo.len() < step {
            shift(
                &mut self.project,
                &mut self.revision,
                &mut self.redo,
                &mut self.undo,
            );
        }
        let (pages, layers) = change::changed(&before, &self.project);
        let change = Change {
            revision: self.revision(),
            created: Vec::new(),
            pages,
            layers,
            history: self.history(),
        };
        let _ = self.changes.send(change.clone());
        Ok(Some(change))
    }
}

/// Moves the top step of `from` to `to`, making its project current and
/// keeping the one it replaces in its place.
fn shift(project: &mut Project, revision: &mut Revision, from: &mut Vec<Step>, to: &mut Vec<Step>) {
    let step = from.pop().expect("a step to move");
    to.push(Step {
        seq: step.seq,
        label: step.label,
        project: std::mem::replace(project, step.project),
        revision: std::mem::replace(revision, step.revision),
    });
}

// This limits the file behind the session, which only the crate can do.
#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{Created, Op};

    #[test]
    fn an_edit_that_runs_out_of_space_changes_nothing() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let mut session = Session::create(dir.path().join("test.khr"), crate::Meta::default())
            .expect("a project");
        let ops = [
            json!({"op": "add_page", "id": "$p", "index": 0, "size": {"width": 512, "height": 512}}),
            json!({"op": "add_layer", "page": "$p", "index": 0, "layer": {"kind": "raster"}}),
        ];
        let change = session
            .apply(Edit {
                label: "test".to_owned(),
                ops: ops
                    .into_iter()
                    .map(|op| serde_json::from_value(op).expect("an op"))
                    .collect(),
            })
            .expect("an edit");
        let Created::Layer { id: raster, .. } = change.created[1] else {
            panic!("{change:?}")
        };
        let limit = |session: &Session, pages: i64| {
            session
                .store
                .conn()
                .query_row(&format!("PRAGMA max_page_count = {pages}"), [], |_| Ok(()))
                .expect("a limit");
        };
        let pages: i64 = session
            .store
            .conn()
            .query_row("PRAGMA page_count", [], |row| row.get(0))
            .expect("a page count");
        limit(&session, pages);

        // Noise doesn't compress, so these tiles can't fit.
        let mut state = 1u32;
        let pixels: Vec<u8> = (0..512 * 512 * 4)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        let paint = Edit {
            label: "paint".to_owned(),
            ops: vec![Op::WritePixels {
                layer: raster.into(),
                rect: Rect {
                    x: 0,
                    y: 0,
                    width: 512,
                    height: 512,
                },
                pixels,
            }],
        };
        let (project, history, revision) =
            (session.project(), session.history(), session.revision());
        let error = session.apply(paint.clone()).expect_err("the disk is full");
        assert!(
            matches!(&error, Error::Sql(error) if error.sqlite_error_code() == Some(rusqlite::ErrorCode::DiskFull)),
            "{error:?}"
        );
        assert_eq!(session.project(), project);
        assert_eq!((session.history(), session.revision()), (history, revision));

        // With room again, the next edit works, and so does undo.
        limit(&session, 1 << 30);
        session.apply(paint).expect("a paint");
        let painted = session.tiles(raster, None).expect("tiles");
        assert_eq!(painted.tiles.len(), 64);
        session.undo().expect("undo").expect("a step");
        assert!(session.tiles(raster, None).expect("tiles").tiles.is_empty());
    }

    #[test]
    fn rename_moves_project_and_duplicate_assigns_fresh_id() {
        let dir = tempfile::tempdir().expect("tempdir");
        let original = dir.path().join("first.khr");
        let renamed = dir.path().join("second.khr");
        let copied = dir.path().join("copy.khr");
        let id = {
            let mut session = Session::create(&original, Meta::default()).expect("create");
            session
                .apply(Edit {
                    label: "add".to_owned(),
                    ops: vec![
                        serde_json::from_value(serde_json::json!({
                            "op": "add_page",
                            "index": 0,
                            "size": { "width": 100, "height": 200 }
                        }))
                        .expect("op"),
                    ],
                })
                .expect("apply");
            session.id()
        };

        Session::rename(&original, &renamed).expect("rename");
        assert!(!original.exists());
        assert!(renamed.exists());
        {
            let session = Session::open(&renamed, Meta::default()).expect("open renamed");
            assert_eq!(session.id(), id);
            assert_eq!(session.project().pages().count(), 1);
        }

        Session::duplicate(&renamed, &copied).expect("duplicate");
        let reopened = Session::open(&copied, Meta::default()).expect("open copy");
        assert_ne!(reopened.id(), id);
        assert_eq!(reopened.project().pages().count(), 1);
    }

    #[test]
    fn move_to_renames_open_session_in_place_without_losing_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let original = dir.path().join("open-first.khr");
        let moved = dir.path().join("open-renamed.khr");

        let mut session = Session::create(&original, Meta::default()).expect("create");
        let id = session.id();
        session
            .apply(Edit {
                label: "add".to_owned(),
                ops: vec![
                    serde_json::from_value(serde_json::json!({
                        "op": "add_page",
                        "index": 0,
                        "size": { "width": 120, "height": 240 }
                    }))
                    .expect("op"),
                ],
            })
            .expect("apply");
        assert_eq!(session.history().current, 1);

        session.move_to(&moved).expect("move_to");
        assert_eq!(session.path(), moved.as_path());
        assert_eq!(session.id(), id);
        assert!(!original.exists());
        assert!(moved.exists());
        assert_eq!(session.project().pages().count(), 1);
        assert_eq!(session.history().current, 1);

        // Subsequent writes and undo persist to the moved database file.
        session
            .apply(Edit {
                label: "add-second".to_owned(),
                ops: vec![
                    serde_json::from_value(serde_json::json!({
                        "op": "add_page",
                        "index": 1,
                        "size": { "width": 120, "height": 240 }
                    }))
                    .expect("op"),
                ],
            })
            .expect("apply after move");
        assert_eq!(session.project().pages().count(), 2);
        drop(session);

        let reopened = Session::open(&moved, Meta::default()).expect("reopen moved");
        assert_eq!(reopened.id(), id);
        assert_eq!(reopened.project().pages().count(), 2);
        assert_eq!(reopened.history().current, 2);
    }

    #[test]
    fn inspect_and_stats_track_translation_and_export_status() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("manga.khr");
        let copy = dir.path().join("manga-copy.khr");
        {
            let mut session = Session::create(&path, Meta::default()).expect("create");
            session
                .apply(Edit {
                    label: "setup".to_owned(),
                    ops: vec![
                        serde_json::from_value(json!({
                            "op": "add_page",
                            "id": "$p1",
                            "index": 0,
                            "size": { "width": 100, "height": 100 }
                        }))
                        .unwrap(),
                        serde_json::from_value(json!({
                            "op": "add_page",
                            "id": "$p2",
                            "index": 1,
                            "size": { "width": 100, "height": 100 }
                        }))
                        .unwrap(),
                        serde_json::from_value(json!({
                            "op": "add_layer",
                            "page": "$p1",
                            "index": 0,
                            "layer": {
                                "kind": "block",
                                "source": {
                                    "content": "こんにちは"
                                },
                                "translation": {
                                    "content": "Hello"
                                }
                            }
                        }))
                        .unwrap(),
                        serde_json::from_value(json!({
                            "op": "add_layer",
                            "page": "$p2",
                            "index": 0,
                            "layer": {
                                "kind": "block",
                                "source": {
                                    "content": "さようなら"
                                }
                            }
                        }))
                        .unwrap(),
                    ],
                })
                .expect("apply");
            let open_stats = session.stats().expect("open stats");
            assert_eq!(open_stats.pages, 2);
            assert_eq!(open_stats.processed_pages, 2);
            assert_eq!(open_stats.completed_pages, 1);
            assert_eq!(open_stats.total_texts, 2);
            assert_eq!(open_stats.translated_texts, 1);
            assert!(open_stats.exported_at_ms.is_none());

            let ts = session.mark_exported().expect("mark_exported");
            assert!(ts > 0);
            assert_eq!(session.stats().expect("stats").exported_at_ms, Some(ts));
        }

        let inspected = Session::inspect(&path).expect("inspect closed file");
        assert_eq!(inspected.pages, 2);
        assert_eq!(inspected.processed_pages, 2);
        assert_eq!(inspected.completed_pages, 1);
        assert_eq!(inspected.total_texts, 2);
        assert_eq!(inspected.translated_texts, 1);
        assert!(inspected.exported_at_ms.is_some());

        // Duplicated projects start with export status cleared.
        Session::duplicate(&path, &copy).expect("duplicate");
        let copy_stats = Session::inspect(&copy).expect("inspect copy");
        assert_eq!(copy_stats.pages, 2);
        assert!(copy_stats.exported_at_ms.is_none());
    }

    #[test]
    fn inspect_and_stats_exclude_textless_pages_from_completed_until_texts_finish() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("textless.khr");
        let block_id;
        {
            let mut session = Session::create(&path, Meta::default()).expect("create");
            let change = session
                .apply(Edit {
                    label: "setup".to_owned(),
                    ops: vec![
                        serde_json::from_value(json!({
                            "op": "add_page",
                            "id": "$p1",
                            "index": 0,
                            "size": { "width": 100, "height": 100 }
                        }))
                        .unwrap(),
                        serde_json::from_value(json!({
                            "op": "add_page",
                            "id": "$p2",
                            "index": 1,
                            "size": { "width": 100, "height": 100 }
                        }))
                        .unwrap(),
                        // Textless page has a detected panel layer but zero text blocks.
                        serde_json::from_value(json!({
                            "op": "add_layer",
                            "page": "$p1",
                            "index": 0,
                            "layer": {
                                "kind": "panel",
                                "outline": "M0 0 L10 0 L10 10 L0 10 Z"
                            }
                        }))
                        .unwrap(),
                        // Second page has an untranslated text block.
                        serde_json::from_value(json!({
                            "op": "add_layer",
                            "page": "$p2",
                            "index": 0,
                            "layer": {
                                "kind": "block",
                                "source": { "content": "テスト" }
                            }
                        }))
                        .unwrap(),
                    ],
                })
                .expect("apply");
            block_id = match change.created[3] {
                Created::Layer { id, .. } => id,
                _ => panic!("expected block layer"),
            };

            let stats = session.stats().expect("stats");
            assert_eq!(stats.pages, 2);
            assert_eq!(stats.total_texts, 1);
            assert_eq!(stats.translated_texts, 0);
            assert_eq!(
                stats.completed_pages, 0,
                "textless pages must not report translated pages while texts remain untranslated"
            );
        }

        let inspected = Session::inspect(&path).expect("inspect");
        assert_eq!(inspected.total_texts, 1);
        assert_eq!(inspected.translated_texts, 0);
        assert_eq!(inspected.completed_pages, 0);

        // Once the single text block is translated, both pages count as complete.
        {
            let mut session = Session::open(&path, Meta::default()).expect("reopen");
            session
                .apply(Edit {
                    label: "translate".to_owned(),
                    ops: vec![Op::SetText {
                        layer: block_id.into(),
                        text: "Test".to_owned(),
                    }],
                })
                .expect("translate");
            let stats = session.stats().expect("stats after translate");
            assert_eq!(stats.translated_texts, 1);
            assert_eq!(stats.completed_pages, 2);
        }
        let inspected_done = Session::inspect(&path).expect("inspect done");
        assert_eq!(inspected_done.completed_pages, 2);
    }

    #[test]
    fn detected_empty_persists_across_reopen_and_clears() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("empty_detect.khr");
        let page_id;
        let bg_hash = Hash::of(b"blank-page");
        let region = Some(Rect {
            x: 0,
            y: 120,
            width: 100,
            height: 200,
        });
        {
            let mut session = Session::create(&path, Meta::default()).expect("create");
            let change = session
                .apply(Edit {
                    label: "setup".to_owned(),
                    ops: vec![
                        serde_json::from_value(json!({
                            "op": "add_page",
                            "index": 0,
                            "size": { "width": 100, "height": 200 }
                        }))
                        .unwrap(),
                    ],
                })
                .expect("apply");
            page_id = change.pages.added[0];
            session
                .set_detected_empty(page_id, Some((bg_hash, region)))
                .expect("record detected_empty");
            assert_eq!(
                session.detected_empty().get(&page_id),
                Some(&(bg_hash, region))
            );
        }
        {
            let mut reopened = Session::open(&path, Meta::default()).expect("reopen");
            assert_eq!(
                reopened.detected_empty().get(&page_id),
                Some(&(bg_hash, region))
            );
            reopened
                .set_detected_empty(page_id, None)
                .expect("clear detected_empty");
            assert!(!reopened.detected_empty().contains_key(&page_id));
        }
        let reopened_again = Session::open(&path, Meta::default()).expect("reopen again");
        assert!(reopened_again.detected_empty().is_empty());
    }
}

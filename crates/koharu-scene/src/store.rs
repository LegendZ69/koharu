//! The project file: one SQLite database holding a project, page images
//! included. Rows are plain: a page is its id and its JSON, its layers inside
//! it, and a tile is its place and the hash of its bytes. This is the only
//! module that speaks SQL.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use imbl::{OrdMap, Vector, ordmap::DiffItem};
use indoc::indoc;
use rusqlite::{Connection, ErrorCode, OpenFlags, OptionalExtension, Transaction, params};
use semver::Version;
use serde::Deserialize;
use serde_rusqlite::from_rows;
use serde_with::{json::JsonString, serde_as};

use crate::{
    Content, Error, Hash, LayerId, Meta, Page, PageId, Project, ProjectId, Rect, Result, Uuid,
    history::{ProjectDigest, StepDiff},
    migrations,
    project::{TileMap, depth_first, ids},
    tiles,
};

/// "KHRU" in SQLite's header, which SQLite reserves for a file format built
/// on it, so opening refuses any other database before reading its rows.
const APPLICATION_ID: i32 = 0x4B48_5255;
/// The format version this build writes.
const VERSION: Version = Version::new(1, 7, 0);
/// Most compressed tiles fit on a page of this size, which keeps them out of
/// overflow chains, each of whose pages is a read of its own.
const PAGE_SIZE: u32 = 16384;

/// `pages` and `blobs` keep their rowids: without one, a row holds only a
/// quarter of a page before spilling, which read tiles five times slower when
/// tried, and a page's row holds its whole layer tree.
const SCHEMA: &str = indoc! {"
    CREATE TABLE project(
      id TEXT PRIMARY KEY,
      version TEXT NOT NULL,
      pages TEXT NOT NULL,
      meta TEXT NOT NULL
    ) STRICT;
    CREATE TABLE pages(id TEXT PRIMARY KEY, page TEXT NOT NULL) STRICT;
    CREATE TABLE tiles(
      layer TEXT NOT NULL,
      x INTEGER NOT NULL,
      y INTEGER NOT NULL,
      hash TEXT NOT NULL,
      PRIMARY KEY(layer, x, y)
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE blobs(hash TEXT PRIMARY KEY, bytes BLOB NOT NULL) STRICT;
"};

/// Auxiliary tables for persistent undo/redo history. Kept compatible with
/// format 1.6.0 so upstream builds can still open the project file; a
/// fingerprint detects if another build modified the project without updating
/// history.
const HISTORY_SCHEMA: &str = indoc! {"
    CREATE TABLE IF NOT EXISTS history_meta(
      id INTEGER PRIMARY KEY CHECK (id = 1),
      current_seq INTEGER NOT NULL,
      fingerprint TEXT NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS history_steps(
      seq INTEGER PRIMARY KEY,
      label TEXT NOT NULL,
      diff BLOB NOT NULL
    ) STRICT;
"};

/// Auxiliary table for lightweight project status metadata (such as last export
/// timestamp). Kept compatible with upstream project files, which ignore
/// unknown tables.
const STATUS_SCHEMA: &str = indoc! {"
    CREATE TABLE IF NOT EXISTS project_status(
      id INTEGER PRIMARY KEY CHECK (id = 1),
      exported_at_ms INTEGER
    ) STRICT;
"};

/// Auxiliary table recording full-page detections that legitimately found no
/// layout layers on a scan, so resumed or project-wide runs skip them even
/// after reopening the project. Ignored by upstream builds.
const DETECTED_SCHEMA: &str = indoc! {"
    CREATE TABLE IF NOT EXISTS detected_pages(
      page TEXT PRIMARY KEY,
      background TEXT NOT NULL,
      region TEXT NOT NULL DEFAULT ''
    ) STRICT;
"};

/// Lightweight project progress & export summary for the start screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProjectFileStats {
    pub pages: u32,
    pub processed_pages: u32,
    pub completed_pages: u32,
    pub total_texts: u32,
    pub translated_texts: u32,
    pub exported_at_ms: Option<i64>,
}

/// One reconstructed history entry loaded from disk.
pub(crate) struct LoadedStep {
    pub seq: i64,
    pub label: String,
    pub project: Project,
}

/// The project, its incremental digest, restored undo/redo stacks, and pages
/// whose scan was already detected with no layout layers.
pub(crate) struct Opened {
    pub project: Project,
    pub digest: ProjectDigest,
    pub undo: Vec<LoadedStep>,
    pub redo: Vec<LoadedStep>,
    pub detected_empty: HashMap<PageId, (Hash, Option<Rect>)>,
}
/// The project row, as any version this build reads holds it: a column a
/// version before it added is missing.
#[serde_as]
#[derive(Deserialize)]
struct ProjectRow {
    id: ProjectId,
    #[serde_as(as = "JsonString")]
    pages: Vector<PageId>,
    #[serde_as(as = "Option<JsonString>")]
    #[serde(default)]
    meta: Option<Meta>,
}

#[serde_as]
#[derive(Deserialize)]
struct PageRow {
    id: PageId,
    #[serde_as(as = "JsonString")]
    page: Page,
}

#[derive(Deserialize)]
struct TileRow {
    layer: LayerId,
    x: i32,
    y: i32,
    hash: Hash,
}

impl From<serde_rusqlite::Error> for Error {
    fn from(error: serde_rusqlite::Error) -> Self {
        Self::corrupt(error)
    }
}

/// The open file. The connection sits in a mutex because the renderer reads
/// tiles from rayon threads.
pub(crate) struct Store {
    conn: Mutex<Connection>,
}

/// The journals SQLite may leave beside a project file. Exclusive locking
/// keeps WAL's index in memory, so there's no `-shm`.
const JOURNALS: [&str; 2] = ["-wal", "-journal"];

fn journal_path(path: &Path, suffix: &str) -> std::path::PathBuf {
    let mut journal = path.as_os_str().to_owned();
    journal.push(suffix);
    journal.into()
}

/// One writer holds a project for as long as it's open, and a second finds it
/// locked at once rather than after a wait.
fn configure(conn: &Connection) -> rusqlite::Result<()> {
    conn.busy_timeout(Duration::ZERO)?;
    conn.execute_batch("PRAGMA locking_mode=EXCLUSIVE; PRAGMA synchronous=NORMAL;")
}

fn flags() -> OpenFlags {
    OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX
}

fn json(value: &impl serde::Serialize) -> String {
    serde_json::to_string(value).expect("project values serialize")
}

impl Store {
    /// Creates a project at `path` holding `meta`, and fails if `path` exists.
    /// A create that fails removes the file, which would refuse both another
    /// create and an open, and its journals, which SQLite would replay into
    /// the next project made there.
    pub(crate) fn create(path: &Path, meta: Meta) -> Result<(Self, Project)> {
        fs_err::File::create_new(path)?;
        let created = Self::initialize(path, meta);
        if created.is_err() {
            // What can't be removed doesn't change what failed.
            let _ = Self::remove(path);
        }
        created
    }

    /// Deletes a project file and the journals beside it, which SQLite would
    /// replay into the next project made there.
    pub(crate) fn remove(path: &Path) -> Result<()> {
        fs_err::remove_file(path)?;
        for suffix in JOURNALS {
            let journal = journal_path(path, suffix);
            match fs_err::remove_file(journal) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    return Err(error.into());
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Renames a closed project file together with any SQLite journals beside it.
    pub(crate) fn rename(from: &Path, to: &Path) -> Result<()> {
        fs_err::rename(from, to)?;
        for suffix in JOURNALS {
            let src = journal_path(from, suffix);
            if src.exists() {
                fs_err::rename(src, journal_path(to, suffix))?;
            }
        }
        Ok(())
    }

    /// Moves this open project file from `from` to `to` while preserving the
    /// live `Session`: checkpoints WAL, closes the SQLite handle cleanly so the
    /// rename works on every OS (including Windows and case-only APFS renames),
    /// renames the file and any sidecars, and reopens the database at `to`.
    /// On failure, rolls back and reopens `from` so the session stays valid.
    pub(crate) fn move_to(&mut self, from: &Path, to: &Path) -> Result<()> {
        if from == to {
            return Ok(());
        }
        let conn_slot = self.conn.get_mut().unwrap_or_else(PoisonError::into_inner);
        let _ = conn_slot.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        let placeholder = Connection::open_in_memory()?;
        let old_conn = std::mem::replace(conn_slot, placeholder);
        drop(old_conn);

        if let Err(error) = Self::rename(from, to) {
            if let Ok(reopened) = Connection::open_with_flags(from, flags()) {
                let _ = configure(&reopened);
                *conn_slot = reopened;
            }
            return Err(error);
        }

        match Connection::open_with_flags(to, flags()).and_then(|conn| {
            configure(&conn)?;
            Ok(conn)
        }) {
            Ok(conn) => {
                *conn_slot = conn;
                Ok(())
            }
            Err(error) => {
                let _ = Self::rename(to, from);
                if let Ok(reopened) = Connection::open_with_flags(from, flags()) {
                    let _ = configure(&reopened);
                    *conn_slot = reopened;
                }
                Err(error.into())
            }
        }
    }

    /// Copies a closed project file (and any SQLite journals beside it) to `to`
    /// and assigns the copy a fresh `ProjectId` so both projects can stay open
    /// side by side without colliding.
    pub(crate) fn duplicate(from: &Path, to: &Path) -> Result<()> {
        let copy = || -> Result<()> {
            fs_err::copy(from, to)?;
            for suffix in JOURNALS {
                let src = journal_path(from, suffix);
                if src.exists() {
                    fs_err::copy(src, journal_path(to, suffix))?;
                }
            }
            let conn = Connection::open_with_flags(to, flags())?;
            configure(&conn)?;
            conn.execute(
                "UPDATE project SET id = ?1",
                params![ProjectId(Uuid::now_v7()).to_string()],
            )?;
            if has_status_table(&conn)? {
                conn.execute("DELETE FROM project_status", [])?;
            }
            Ok(())
        };
        if let Err(error) = copy() {
            let _ = Self::remove(to);
            return Err(error);
        }
        Ok(())
    }

    fn initialize(path: &Path, meta: Meta) -> Result<(Self, Project)> {
        let conn = Connection::open_with_flags(path, flags())?;
        configure(&conn)?;
        conn.execute_batch(&format!(
            "PRAGMA page_size={PAGE_SIZE};
             PRAGMA auto_vacuum=INCREMENTAL;
             PRAGMA journal_mode=WAL;
             PRAGMA application_id={APPLICATION_ID};
             {SCHEMA}
             {HISTORY_SCHEMA}"
        ))?;
        let mut project = Project::new(ProjectId(Uuid::now_v7()));
        project.meta = meta;
        conn.execute(
            "INSERT INTO project VALUES (?1, ?2, ?3, ?4)",
            params![
                project.id.to_string(),
                VERSION.to_string(),
                json(&project.order),
                json(&project.meta),
            ],
        )?;
        Ok((
            Self {
                conn: Mutex::new(conn),
            },
            project,
        ))
    }

    /// Opens a project and takes its lock, `meta` standing for what a file
    /// from before projects held it lacks. Nothing is written until the file
    /// has shown it is a valid project this build reads.
    pub(crate) fn open(path: &Path, meta: Meta) -> Result<(Self, Opened)> {
        let conn = Connection::open_with_flags(path, flags())?;
        let opening = |error: rusqlite::Error| match error.sqlite_error_code() {
            Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked) => {
                Error::ProjectLocked(path.to_owned())
            }
            Some(ErrorCode::NotADatabase) => Error::corrupt("this is not a Koharu project"),
            _ => error.into(),
        };
        configure(&conn).map_err(opening)?;
        let application_id: i32 = conn
            .query_row("PRAGMA application_id", [], |row| row.get(0))
            .map_err(opening)?;
        if application_id != APPLICATION_ID {
            return Err(Error::corrupt("this is not a Koharu project"));
        }
        let project = load(&conn, meta)?;
        let digest = ProjectDigest::of(&project);
        let stored = stored_blobs(&conn)?;
        let (undo, redo, history_action) = load_history(&conn, &project, &digest, &stored)?;
        sweep(&conn, &project, &undo, &redo, &stored, history_action)?;
        let detected_empty = read_detected_empty(&conn)?;
        Ok((
            Self {
                conn: Mutex::new(conn),
            },
            Opened {
                project,
                digest,
                undo,
                redo,
                detected_empty,
            },
        ))
    }

    /// The format version the file holds: the one it was opened at, until
    /// this build first writes to it.
    pub(crate) fn version(&self) -> Result<String> {
        Ok(self
            .conn()
            .query_row("SELECT version FROM project", [], |row| row.get(0))?)
    }

    pub(crate) fn conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Blobs' bytes, in order, under one hold of the lock.
    pub(crate) fn blobs<'h>(
        &self,
        hashes: impl IntoIterator<Item = &'h Hash>,
    ) -> Result<Vec<Vec<u8>>> {
        let conn = self.conn();
        hashes.into_iter().map(|hash| blob(&conn, hash)).collect()
    }

    /// A write, which first makes the file this build's: it takes the
    /// migrations since its own version, then this build's version,
    /// so an older build refuses it as too new rather than as corrupt, and
    /// then the project row whole, since reading filled in what it lacked. A
    /// write that fails leaves the file as it was.
    pub(crate) fn begin(&mut self) -> Result<Tx<'_>> {
        let conn = self.conn.get_mut().unwrap_or_else(PoisonError::into_inner);
        let tx = conn.transaction()?;
        let stored: String = tx.query_row("SELECT version FROM project", [], |row| row.get(0))?;
        // Opening refused a version this build can't read.
        let stored = Version::parse(&stored).map_err(Error::corrupt)?;
        let upgraded = stored != VERSION;
        if upgraded {
            migrations::migrate(&tx, &stored)?;
            tx.execute("UPDATE project SET version = ?1", [VERSION.to_string()])?;
        }
        Ok(Tx { tx, upgraded })
    }

    /// Clears persisted undo/redo history tables without changing the project.
    pub(crate) fn clear_history(&mut self) -> Result<()> {
        let conn = self.conn.get_mut().unwrap_or_else(PoisonError::into_inner);
        if has_history_tables(conn)? {
            let tx = conn.transaction()?;
            tx.execute("DELETE FROM history_steps", [])?;
            tx.execute("DELETE FROM history_meta", [])?;
            tx.commit()?;
        }
        Ok(())
    }

    /// Records the current timestamp as the project's last export time.
    pub(crate) fn mark_exported(&mut self) -> Result<i64> {
        let conn = self.conn.get_mut().unwrap_or_else(PoisonError::into_inner);
        conn.execute_batch(STATUS_SCHEMA)?;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
        conn.execute(
            "INSERT OR REPLACE INTO project_status(id, exported_at_ms) VALUES (1, ?1)",
            params![now_ms],
        )?;
        Ok(now_ms)
    }

    /// Returns the last export timestamp recorded in this project, if any.
    pub(crate) fn exported_at_ms(&self) -> Result<Option<i64>> {
        read_exported_at_ms(&self.conn())
    }

    /// Persists or clears the scan signature `(background, region)` for a page
    /// whose full-page detection completed with zero layout layers.
    pub(crate) fn set_detected_empty(
        &mut self,
        page: PageId,
        background: Option<(Hash, Option<Rect>)>,
    ) -> Result<()> {
        let conn = self.conn.get_mut().unwrap_or_else(PoisonError::into_inner);
        match background {
            Some((hash, region)) => {
                conn.execute_batch(DETECTED_SCHEMA)?;
                let region = region.map_or_else(String::new, |r| json(&r));
                conn.execute(
                    "INSERT OR REPLACE INTO detected_pages(page, background, region) VALUES (?1, ?2, ?3)",
                    params![page.to_string(), hash.to_string(), region],
                )?;
            }
            None if has_table(conn, "detected_pages")? => {
                conn.execute(
                    "DELETE FROM detected_pages WHERE page = ?1",
                    params![page.to_string()],
                )?;
            }
            None => {}
        }
        Ok(())
    }

    /// Reads lightweight page/translation/export statistics from a closed
    /// project file without loading tiles or blobs.
    pub(crate) fn inspect_file(path: &Path) -> Result<ProjectFileStats> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(Duration::ZERO)?;
        let application_id: i32 = conn.query_row("PRAGMA application_id", [], |row| row.get(0))?;
        if application_id != APPLICATION_ID {
            return Err(Error::corrupt("this is not a Koharu project"));
        }
        let exported_at_ms = read_exported_at_ms(&conn)?;
        let mut stats = ProjectFileStats {
            exported_at_ms,
            ..ProjectFileStats::default()
        };
        let mut textless_processed = 0u32;
        let mut stmt = conn.prepare("SELECT page FROM pages")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let raw: String = row.get(0)?;
            let page: InspectPage = serde_json::from_str(&raw).map_err(Error::corrupt)?;
            stats.pages = stats.pages.saturating_add(1);
            let mut page_texts = 0u32;
            let mut page_translated = 0u32;
            count_inspect_layers(&page.layers, &mut page_texts, &mut page_translated);
            let has_layers = !page.layers.is_empty();
            if has_layers {
                stats.processed_pages = stats.processed_pages.saturating_add(1);
            }
            stats.total_texts = stats.total_texts.saturating_add(page_texts);
            stats.translated_texts = stats.translated_texts.saturating_add(page_translated);
            if page_texts > 0 && page_translated >= page_texts {
                stats.completed_pages = stats.completed_pages.saturating_add(1);
            } else if has_layers && page_texts == 0 {
                textless_processed = textless_processed.saturating_add(1);
            }
        }
        if stats.total_texts == 0 || stats.translated_texts >= stats.total_texts {
            stats.completed_pages = stats.completed_pages.saturating_add(textless_processed);
        }
        Ok(stats)
    }
}

#[derive(Deserialize)]
struct InspectPage {
    #[serde(default)]
    layers: Vec<InspectLayer>,
}

#[derive(Deserialize)]
struct InspectLayer {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    translation: Option<InspectText>,
    #[serde(default)]
    children: Vec<InspectLayer>,
}

#[derive(Deserialize)]
struct InspectText {
    #[serde(default)]
    content: InspectRichText,
}

#[derive(Default, Deserialize)]
#[serde(untagged)]
enum InspectRichText {
    #[default]
    Empty,
    Plain(String),
    Spans(Vec<InspectSpan>),
}

impl InspectRichText {
    fn has_non_whitespace(&self) -> bool {
        match self {
            Self::Empty => false,
            Self::Plain(text) => !text.trim().is_empty(),
            Self::Spans(spans) => spans.iter().any(|span| !span.insert.trim().is_empty()),
        }
    }
}

#[derive(Deserialize)]
struct InspectSpan {
    #[serde(default)]
    insert: String,
}

fn count_inspect_layers(layers: &[InspectLayer], texts: &mut u32, translated: &mut u32) {
    for layer in layers {
        if layer.kind == "block" {
            *texts = texts.saturating_add(1);
            if layer
                .translation
                .as_ref()
                .is_some_and(|text| text.content.has_non_whitespace())
            {
                *translated = translated.saturating_add(1);
            }
        }
        if !layer.children.is_empty() {
            count_inspect_layers(&layer.children, texts, translated);
        }
    }
}

/// Computes `ProjectFileStats` from an in-memory `Project`.
pub(crate) fn compute_project_stats(
    project: &Project,
    exported_at_ms: Option<i64>,
) -> ProjectFileStats {
    let mut stats = ProjectFileStats {
        exported_at_ms,
        ..ProjectFileStats::default()
    };
    let mut textless_processed = 0u32;
    for page in project.pages() {
        stats.pages = stats.pages.saturating_add(1);
        let mut page_texts = 0u32;
        let mut page_translated = 0u32;
        for layer in depth_first(&page.layers) {
            if let Content::Block(block) = &layer.content {
                page_texts = page_texts.saturating_add(1);
                if block
                    .translation
                    .as_ref()
                    .is_some_and(|text| text.content.0.iter().any(|s| !s.insert.trim().is_empty()))
                {
                    page_translated = page_translated.saturating_add(1);
                }
            }
        }
        let has_layers = !page.layers.is_empty();
        if has_layers {
            stats.processed_pages = stats.processed_pages.saturating_add(1);
        }
        stats.total_texts = stats.total_texts.saturating_add(page_texts);
        stats.translated_texts = stats.translated_texts.saturating_add(page_translated);
        if page_texts > 0 && page_translated >= page_texts {
            stats.completed_pages = stats.completed_pages.saturating_add(1);
        } else if has_layers && page_texts == 0 {
            textless_processed = textless_processed.saturating_add(1);
        }
    }
    if stats.total_texts == 0 || stats.translated_texts >= stats.total_texts {
        stats.completed_pages = stats.completed_pages.saturating_add(textless_processed);
    }
    stats
}

fn has_table(conn: &Connection, name: &str) -> Result<bool> {
    let exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![name],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    Ok(exists)
}

fn has_status_table(conn: &Connection) -> Result<bool> {
    has_table(conn, "project_status")
}

fn read_detected_empty(conn: &Connection) -> Result<HashMap<PageId, (Hash, Option<Rect>)>> {
    if !has_table(conn, "detected_pages")? {
        return Ok(HashMap::new());
    }
    let mut stmt = conn.prepare("SELECT page, background, region FROM detected_pages")?;
    let mut rows = stmt.query([])?;
    let mut out = HashMap::new();
    while let Some(row) = rows.next()? {
        let page_raw: String = row.get(0)?;
        let hash_raw: String = row.get(1)?;
        let region_raw: String = row.get(2)?;
        let Ok(page) = page_raw.parse::<Uuid>().map(PageId) else {
            continue;
        };
        let Ok(hash) = hash_raw.parse::<Hash>() else {
            continue;
        };
        let region = if region_raw.is_empty() {
            None
        } else {
            match serde_json::from_str::<Rect>(&region_raw) {
                Ok(rect) => Some(rect),
                Err(_) => continue,
            }
        };
        out.insert(page, (hash, region));
    }
    Ok(out)
}

fn read_exported_at_ms(conn: &Connection) -> Result<Option<i64>> {
    if !has_status_table(conn)? {
        return Ok(None);
    }
    let ts: Option<Option<i64>> = conn
        .query_row(
            "SELECT exported_at_ms FROM project_status WHERE id = 1",
            [],
            |row| row.get(0),
        )
        .optional()?;
    Ok(ts.flatten())
}

/// Every blob the project names: its tiles, its images' files, and its pages'
/// backgrounds.
fn named(project: &Project) -> HashSet<Hash> {
    let tiles = project
        .tiles
        .values()
        .flat_map(|tiles| tiles.values().copied());
    let files = project
        .pages
        .values()
        .flat_map(|page| depth_first(&page.layers))
        .filter_map(|layer| match &layer.content {
            Content::Image(image) => Some(image.file),
            _ => None,
        });
    let backgrounds = project
        .pages
        .values()
        .filter_map(|page| page.background.map(|background| background.file));
    tiles.chain(files).chain(backgrounds).collect()
}

enum HistoryCleanup {
    None,
    ClearAll,
    Prune {
        min_undo_seq: Option<i64>,
        max_redo_seq: Option<i64>,
        current_seq: i64,
    },
}

fn stored_blobs(conn: &Connection) -> Result<HashSet<Hash>> {
    let mut stored = HashSet::new();
    let mut statement = conn.prepare("SELECT hash FROM blobs")?;
    for hash in from_rows::<(Hash,)>(statement.query([])?) {
        stored.insert(hash?.0);
    }
    Ok(stored)
}

fn has_history_tables(conn: &Connection) -> Result<bool> {
    let count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN ('history_meta', 'history_steps')",
        [],
        |row| row.get(0),
    )?;
    Ok(count == 2)
}

/// Loads persisted undo/redo stacks if the auxiliary history tables exist and
/// match `digest`. If an older or upstream build modified the project or swept
/// older blobs, history is gracefully pruned or discarded without failing open.
fn load_history(
    conn: &Connection,
    project: &Project,
    digest: &ProjectDigest,
    stored: &HashSet<Hash>,
) -> Result<(Vec<LoadedStep>, Vec<LoadedStep>, HistoryCleanup)> {
    if !has_history_tables(conn)? {
        return Ok((Vec::new(), Vec::new(), HistoryCleanup::None));
    }
    let meta: Option<(i64, String)> = conn
        .query_row(
            "SELECT current_seq, fingerprint FROM history_meta WHERE id = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let Some((current_seq, fingerprint)) = meta else {
        let has_orphan_steps: bool = conn
            .query_row("SELECT 1 FROM history_steps LIMIT 1", [], |_| Ok(true))
            .optional()?
            .unwrap_or(false);
        let cleanup = if has_orphan_steps {
            HistoryCleanup::ClearAll
        } else {
            HistoryCleanup::None
        };
        return Ok((Vec::new(), Vec::new(), cleanup));
    };
    if fingerprint != digest.hash().to_string() {
        return Ok((Vec::new(), Vec::new(), HistoryCleanup::ClearAll));
    }

    let mut stmt = conn.prepare("SELECT seq, label, diff FROM history_steps ORDER BY seq ASC")?;
    let rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Vec<u8>>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    let mut applied = Vec::new();
    let mut undone = Vec::new();
    for (seq, label, bytes) in rows {
        let Ok(diff) = StepDiff::decode(&bytes) else {
            return Ok((Vec::new(), Vec::new(), HistoryCleanup::ClearAll));
        };
        if seq <= current_seq {
            applied.push((seq, label, diff));
        } else {
            undone.push((seq, label, diff));
        }
    }

    let mut pruned = false;
    let mut undo_rev = Vec::with_capacity(applied.len());
    let mut cursor = project.clone();
    for (seq, label, diff) in applied.into_iter().rev() {
        match diff.apply_backward(&cursor) {
            Ok(before) if named(&before).iter().all(|h| stored.contains(h)) => {
                cursor = before.clone();
                undo_rev.push(LoadedStep {
                    seq,
                    label,
                    project: before,
                });
            }
            _ => {
                pruned = true;
                break;
            }
        }
    }
    undo_rev.reverse();

    let mut redo_fwd = Vec::with_capacity(undone.len());
    let mut cursor = project.clone();
    for (seq, label, diff) in undone {
        match diff.apply_forward(&cursor) {
            Ok(after) if named(&after).iter().all(|h| stored.contains(h)) => {
                cursor = after.clone();
                redo_fwd.push(LoadedStep {
                    seq,
                    label,
                    project: after,
                });
            }
            _ => {
                pruned = true;
                break;
            }
        }
    }
    // Redo stack is LIFO (next redo is at the end).
    redo_fwd.reverse();

    let cleanup = if pruned {
        HistoryCleanup::Prune {
            min_undo_seq: undo_rev.first().map(|s| s.seq),
            max_redo_seq: redo_fwd.first().map(|s| s.seq),
            current_seq,
        }
    } else {
        HistoryCleanup::None
    };

    Ok((undo_rev, redo_fwd, cleanup))
}

/// Fails if a blob the current project names is missing, then removes blobs
/// not named by either the current project or any retained history step.
fn sweep(
    conn: &Connection,
    project: &Project,
    undo: &[LoadedStep],
    redo: &[LoadedStep],
    stored: &HashSet<Hash>,
    history_cleanup: HistoryCleanup,
) -> Result<()> {
    let current_named = named(project);
    if let Some(missing) = current_named.iter().find(|hash| !stored.contains(hash)) {
        return Err(Error::corrupt(format!("blob {missing} is missing")));
    }
    let mut live = current_named;
    for step in undo.iter().chain(redo.iter()) {
        live.extend(named(&step.project));
    }
    let unnamed: Vec<&Hash> = stored.iter().filter(|hash| !live.contains(hash)).collect();
    if unnamed.is_empty() && matches!(history_cleanup, HistoryCleanup::None) {
        return Ok(());
    }
    let tx = conn.unchecked_transaction()?;
    match history_cleanup {
        HistoryCleanup::None => {}
        HistoryCleanup::ClearAll => {
            tx.execute("DELETE FROM history_steps", [])?;
            tx.execute("DELETE FROM history_meta", [])?;
        }
        HistoryCleanup::Prune {
            min_undo_seq,
            max_redo_seq,
            current_seq,
        } => {
            match min_undo_seq {
                Some(min_seq) => {
                    tx.execute("DELETE FROM history_steps WHERE seq < ?1", [min_seq])?;
                }
                None => {
                    tx.execute("DELETE FROM history_steps WHERE seq <= ?1", [current_seq])?;
                }
            }
            match max_redo_seq {
                Some(max_seq) => {
                    tx.execute("DELETE FROM history_steps WHERE seq > ?1", [max_seq])?;
                }
                None => {
                    tx.execute("DELETE FROM history_steps WHERE seq > ?1", [current_seq])?;
                }
            }
        }
    }
    for hash in &unnamed {
        tx.prepare_cached("DELETE FROM blobs WHERE hash = ?1")?
            .execute([hash.to_string()])?;
    }
    tx.commit()?;
    if !unnamed.is_empty() {
        // Each row returned is a freed page, and it stops if nothing steps it.
        let mut vacuum = conn.prepare("PRAGMA incremental_vacuum")?;
        let mut steps = vacuum.query([])?;
        while steps.next()?.is_some() {}
    }
    Ok(())
}

fn blob(conn: &Connection, hash: &Hash) -> Result<Vec<u8>> {
    conn.prepare_cached("SELECT bytes FROM blobs WHERE hash = ?1")?
        .query_row([hash.to_string()], |row| row.get(0))
        .optional()?
        .ok_or_else(|| Error::NotFound(format!("file {hash}")))
}

fn load(conn: &Connection, meta: Meta) -> Result<Project> {
    let one = || Error::corrupt("a project has one project row");
    // A reader opens any version up to its own with the same major version,
    // since an addition needs no decoder. The rows of any other version mean
    // something this build can't know, so only its version is read.
    let version: String = conn
        .query_row("SELECT version FROM project", [], |row| row.get(0))
        .optional()?
        .ok_or_else(one)?;
    let readable = Version::parse(&version).is_ok_and(|stored| {
        stored.major == VERSION.major && stored <= VERSION && stored.pre.is_empty()
    });
    if !readable {
        return Err(Error::Version(version));
    }
    let mut statement = conn.prepare("SELECT * FROM project")?;
    let rows: Vec<ProjectRow> =
        from_rows(statement.query([])?).collect::<std::result::Result<_, _>>()?;
    let [row] = <[ProjectRow; 1]>::try_from(rows).map_err(|_| one())?;
    let mut project = Project::new(row.id);
    project.order = row.pages;
    project.meta = row.meta.unwrap_or(meta);

    let mut statement = conn.prepare("SELECT id, page FROM pages")?;
    for row in from_rows::<PageRow>(statement.query([])?) {
        let row = row?;
        if row.page.id != row.id {
            return Err(Error::corrupt(format!(
                "page {} is stored under {}",
                row.page.id, row.id
            )));
        }
        for id in ids(&row.page.layers) {
            project.index.insert(id, row.id);
        }
        project.pages.insert(row.id, row.page);
    }

    // A tile whose pixels lie past what an `i32` holds would overflow every
    // read of it.
    let fits = |at: i32| i32::try_from(i64::from(at) * tiles::SIZE).is_ok();
    let mut statement = conn.prepare("SELECT layer, x, y, hash FROM tiles")?;
    for row in from_rows::<TileRow>(statement.query([])?) {
        let row = row?;
        if !fits(row.x) || !fits(row.y) {
            return Err(Error::corrupt(format!(
                "a tile of layer {} sits out of range",
                row.layer
            )));
        }
        project
            .tiles
            .entry(row.layer)
            .or_default()
            .insert((row.x, row.y), row.hash);
    }
    Ok(project)
}

/// A write in progress. Dropping it without `commit` rolls it back, blobs
/// included.
pub(crate) struct Tx<'c> {
    tx: Transaction<'c>,
    /// Whether this write upgrades the file, whose project row it writes
    /// whole.
    upgraded: bool,
}

impl Tx<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        Ok(self.tx.commit()?)
    }

    /// Stores `bytes` under their hash, once.
    pub(crate) fn put_blob(&self, bytes: &[u8]) -> Result<Hash> {
        let hash = Hash::of(bytes);
        self.tx
            .prepare_cached("INSERT OR IGNORE INTO blobs VALUES (?1, ?2)")?
            .execute(params![hash.to_string(), bytes])?;
        Ok(hash)
    }

    pub(crate) fn blob(&self, hash: &Hash) -> Result<Vec<u8>> {
        blob(&self.tx, hash)
    }

    pub(crate) fn has_blob(&self, hash: &Hash) -> Result<bool> {
        Ok(self
            .tx
            .prepare_cached("SELECT 1 FROM blobs WHERE hash = ?1")?
            .exists([hash.to_string()])?)
    }

    /// Writes what differs between `before`, as the file holds it, and
    /// `after`. `OrdMap::diff` skips the parts the two share.
    pub(crate) fn write_diff(&self, before: &Project, after: &Project) -> Result<()> {
        let conn = &self.tx;
        if self.upgraded || before.meta != after.meta {
            conn.prepare_cached("UPDATE project SET meta = ?1")?
                .execute([json(&after.meta)])?;
        }
        if self.upgraded || before.order != after.order {
            conn.prepare_cached("UPDATE project SET pages = ?1")?
                .execute([json(&after.order)])?;
        }
        for item in before.pages.diff(&after.pages) {
            match item {
                DiffItem::Add(id, page)
                | DiffItem::Update {
                    new: (id, page), ..
                } => {
                    conn.prepare_cached("INSERT OR REPLACE INTO pages VALUES (?1, ?2)")?
                        .execute([id.to_string(), json(page)])?;
                }
                DiffItem::Remove(id, _) => {
                    conn.prepare_cached("DELETE FROM pages WHERE id = ?1")?
                        .execute([id.to_string()])?;
                }
            }
        }
        let empty = OrdMap::new();
        for item in before.tiles.diff(&after.tiles) {
            let (layer, old, new): (&LayerId, &TileMap, &TileMap) = match item {
                DiffItem::Add(layer, new) => (layer, &empty, new),
                DiffItem::Update { old, new } => (new.0, old.1, new.1),
                DiffItem::Remove(layer, old) => (layer, old, &empty),
            };
            self.write_tiles(*layer, old, new)?;
        }
        Ok(())
    }

    fn write_tiles(&self, layer: LayerId, old: &TileMap, new: &TileMap) -> Result<()> {
        let layer = layer.to_string();
        for item in old.diff(new) {
            match item {
                DiffItem::Add((x, y), hash)
                | DiffItem::Update {
                    new: ((x, y), hash),
                    ..
                } => {
                    self.tx
                        .prepare_cached("INSERT OR REPLACE INTO tiles VALUES (?1, ?2, ?3, ?4)")?
                        .execute(params![layer, x, y, hash.to_string()])?;
                }
                DiffItem::Remove((x, y), _) => {
                    self.tx
                        .prepare_cached("DELETE FROM tiles WHERE layer = ?1 AND x = ?2 AND y = ?3")?
                        .execute(params![layer, x, y])?;
                }
            }
        }
        Ok(())
    }

    fn ensure_history_tables(&self) -> Result<()> {
        self.tx.execute_batch(HISTORY_SCHEMA)?;
        Ok(())
    }

    /// Persists a new history step, truncating any redo branch above
    /// `current_seq`, evicting steps at or below `evict_seq`, and updating the
    /// project fingerprint — all atomically inside the edit transaction.
    pub(crate) fn push_history_step(
        &self,
        current_seq: i64,
        next_seq: i64,
        label: &str,
        diff: &StepDiff,
        evict_seq: Option<i64>,
        fingerprint: &Hash,
    ) -> Result<()> {
        self.ensure_history_tables()?;
        let encoded = diff.encode()?;
        self.tx
            .prepare_cached("DELETE FROM history_steps WHERE seq > ?1")?
            .execute([current_seq])?;
        self.tx
            .prepare_cached("INSERT INTO history_steps(seq, label, diff) VALUES (?1, ?2, ?3)")?
            .execute(params![next_seq, label, encoded])?;
        if let Some(evict) = evict_seq {
            self.tx
                .prepare_cached("DELETE FROM history_steps WHERE seq <= ?1")?
                .execute([evict])?;
        }
        self.tx
            .prepare_cached(
                "INSERT OR REPLACE INTO history_meta(id, current_seq, fingerprint) VALUES (1, ?1, ?2)",
            )?
            .execute(params![next_seq, fingerprint.to_string()])?;
        Ok(())
    }

    /// Updates the persisted history cursor on undo / redo / go_to.
    pub(crate) fn set_history_cursor(&self, target_seq: i64, fingerprint: &Hash) -> Result<()> {
        self.ensure_history_tables()?;
        self.tx
            .prepare_cached(
                "INSERT OR REPLACE INTO history_meta(id, current_seq, fingerprint) VALUES (1, ?1, ?2)",
            )?
            .execute(params![target_seq, fingerprint.to_string()])?;
        Ok(())
    }
}

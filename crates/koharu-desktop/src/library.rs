//! The projects the start view lists: `.khr` files in one folder.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, bail, ensure};
use koharu_renderer::RendererConfig;
use koharu_scene::{EXTENSION, Meta, PageId, ProjectFileStats, Session};
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher as _};
use parking_lot::Mutex;
use sanitize_filename::OptionsForCheck;
use serde::{Deserialize, Serialize};
use specta::Type;

/// Metadata for one project row on the start screen.
#[derive(Clone, Debug, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ProjectSummary {
    pub name: String,
    pub modified_ms: f64,
    pub pages: u32,
    pub processed_pages: u32,
    pub completed_pages: u32,
    pub total_texts: u32,
    pub translated_texts: u32,
    pub exported: bool,
    pub exported_at_ms: Option<f64>,
}

/// One recently deleted project held in delete history so deletion can be
/// inspected, selectively restored, or permanently removed.
#[derive(Clone, Debug, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct DeletedProject {
    pub id: String,
    pub name: String,
    pub deleted_at_ms: f64,
    pub pages: u32,
    pub completed_pages: u32,
    pub size_bytes: u64,
}

/// Outcome of restoring a recently deleted project from delete history.
#[derive(Clone, Debug, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct RestoredProject {
    pub id: String,
    pub original_name: String,
    pub name: String,
}

const MAX_TRASH_ENTRIES: usize = 25;
const TRASH_META_FILE: &str = "meta.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StagedExternal {
    original: PathBuf,
    staged_rel: PathBuf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrashedMeta {
    id: String,
    name: String,
    original_path: PathBuf,
    staged_file: String,
    last_page: Option<PageId>,
    external: Vec<StagedExternal>,
    external_notified: bool,
    deleted_at_ms: f64,
    pages: u32,
    completed_pages: u32,
    size_bytes: u64,
}

struct TrashedProject {
    meta: TrashedMeta,
    trash_dir: PathBuf,
}

impl TrashedProject {
    fn staged_path(&self) -> PathBuf {
        self.trash_dir.join(&self.meta.staged_file)
    }

    fn summary(&self) -> DeletedProject {
        DeletedProject {
            id: self.meta.id.clone(),
            name: self.meta.name.clone(),
            deleted_at_ms: self.meta.deleted_at_ms,
            pages: self.meta.pages,
            completed_pages: self.meta.completed_pages,
            size_bytes: self.meta.size_bytes,
        }
    }
}

/// Metadata for a trashed entry that was evicted or purged before its external
/// deletion notification fired.
pub struct PurgedProject {
    pub id: String,
    pub name: String,
    pub original_path: PathBuf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
    wal_modified: Option<SystemTime>,
    wal_len: u64,
}

type CachedStats = (FileStamp, ProjectFileStats);

/// The projects folder.
pub struct Library {
    root: PathBuf,
    stats_cache: Mutex<HashMap<PathBuf, CachedStats>>,
    last_pages_lock: Mutex<()>,
    trash: Mutex<Vec<TrashedProject>>,
}

impl Library {
    pub fn new(root: PathBuf) -> Result<Self> {
        fs_err::create_dir_all(&root)?;
        let trash = load_persisted_trash(&root.join(".trash"));
        Ok(Self {
            root,
            stats_cache: Mutex::new(HashMap::new()),
            last_pages_lock: Mutex::new(()),
            trash: Mutex::new(trash),
        })
    }

    fn trash_root(&self) -> PathBuf {
        self.root.join(".trash")
    }

    pub fn data_dir(&self) -> PathBuf {
        self.root.parent().unwrap_or(&self.root).to_path_buf()
    }

    /// Lists managed projects with modification time, translation progress,
    /// and export status. Closed files are inspected without loading tiles or
    /// blobs and cached by `(mtime, size)`; open projects read in-memory stats
    /// through `open_stats`.
    pub fn list_summaries(
        &self,
        open_stats: impl Fn(&str) -> Option<ProjectFileStats>,
    ) -> Result<Vec<ProjectSummary>> {
        let mut seen = HashSet::new();
        let mut entries: Vec<(Option<SystemTime>, ProjectSummary)> = Vec::new();
        for entry in fs_err::read_dir(&self.root)? {
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_ok_and(|kind| kind.is_file()) {
                continue;
            }
            let path = entry.path();
            let Some(name) = path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case(EXTENSION))
                .then(|| Some(path.file_stem()?.to_str()?.to_owned()))
                .flatten()
            else {
                continue;
            };
            seen.insert(path.clone());
            let stamp = file_stamp(&path, entry.metadata().ok());
            let modified = match (stamp.modified, stamp.wal_modified) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            let stats = if let Some(live) = open_stats(&name) {
                live
            } else {
                let cached = self
                    .stats_cache
                    .lock()
                    .get(&path)
                    .filter(|(cached_stamp, _)| *cached_stamp == stamp)
                    .map(|(_, stats)| *stats);
                if let Some(stats) = cached {
                    stats
                } else {
                    match Session::inspect(&path) {
                        Ok(stats) => {
                            self.stats_cache.lock().insert(path, (stamp, stats));
                            stats
                        }
                        Err(error) => {
                            tracing::debug!(
                                project = %name,
                                "skipping start-screen stats inspection: {error}"
                            );
                            ProjectFileStats::default()
                        }
                    }
                }
            };
            let modified_ms = modified
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map_or(0.0, |dur| dur.as_millis() as f64);
            entries.push((
                modified,
                ProjectSummary {
                    name,
                    modified_ms,
                    pages: stats.pages,
                    processed_pages: stats.processed_pages,
                    completed_pages: stats.completed_pages,
                    total_texts: stats.total_texts,
                    translated_texts: stats.translated_texts,
                    exported: stats.exported_at_ms.is_some(),
                    exported_at_ms: stats.exported_at_ms.map(|ms| ms as f64),
                },
            ));
        }
        self.stats_cache
            .lock()
            .retain(|path, _| seen.contains(path));
        entries.sort_by(|(a_changed, a), (b_changed, b)| {
            b_changed
                .cmp(a_changed)
                .then_with(|| alphanumeric_sort::compare_str(&a.name, &b.name))
        });
        Ok(entries.into_iter().map(|(_, summary)| summary).collect())
    }

    /// Creates a new project derived from `raw_base`, appending a numeric
    /// suffix when needed so importing into a new project never collides.
    pub fn create_unique(&self, raw_base: &str) -> Result<(String, Session)> {
        let base = sanitized_project_name(raw_base);
        let name = if !self.path(&base)?.exists() {
            base
        } else {
            let mut chosen = None;
            for n in 2u32..=9999 {
                let candidate = format!("{base} ({n})");
                if !self.path(&candidate)?.exists() {
                    chosen = Some(candidate);
                    break;
                }
            }
            chosen.with_context(|| format!("couldn't pick a free project name for {base:?}"))?
        };
        let session = self.create(&name)?;
        Ok((name, session))
    }

    pub fn create(&self, name: &str) -> Result<Session> {
        let path = self.path(name)?;
        if path.exists() {
            bail!("a project named {name:?} already exists");
        }
        Session::create(&path, preferred()?)
            .with_context(|| format!("failed to create {}", path.display()))
    }

    pub fn open(&self, name: &str) -> Result<Session> {
        self.load(&self.path(name)?)
    }

    /// The project file at `path`, in this folder or not. Touches its modified
    /// time after opening succeeds so recently opened projects surface first.
    pub fn load(&self, path: &Path) -> Result<Session> {
        let session = Session::open(path, preferred()?)
            .with_context(|| format!("failed to open {}", path.display()))?;
        Self::touch_path(path);
        Ok(session)
    }

    /// Updates a managed project's last-modified timestamp (e.g. when opened or focused).
    pub fn touch(&self, name: &str) {
        if let Ok(path) = self.path(name) {
            Self::touch_path(&path);
        }
    }

    /// Updates `path`'s filesystem modification time to now so recent-activity
    /// sorting reflects opens as well as edits.
    pub fn touch_path(path: &Path) {
        let now = SystemTime::now();
        let opened = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .or_else(|_| std::fs::File::open(path));
        if let Ok(file) = opened {
            let _ = file.set_modified(now);
        }
    }

    pub fn exists(&self, name: &str) -> Result<bool> {
        Ok(self.path(name)?.try_exists()?)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Watches the projects folder for created, modified, renamed, or deleted
    /// `.khr` files (and their SQLite sidecars), invoking `on_change` on each
    /// relevant filesystem event.
    pub fn watch(&self, on_change: impl Fn() + Send + 'static) -> Result<RecommendedWatcher> {
        fs_err::create_dir_all(&self.root)?;
        let watched_root = fs_err::canonicalize(&self.root).unwrap_or_else(|_| self.root.clone());
        let mut watcher = notify::recommended_watcher(
            move |result: notify::Result<notify::Event>| match result {
                Ok(event) => {
                    if should_refresh_projects_event(&watched_root, &event) {
                        on_change();
                    }
                }
                Err(error) => {
                    tracing::debug!("projects folder watcher error: {error}");
                    on_change();
                }
            },
        )?;
        watcher.watch(&self.root, RecursiveMode::NonRecursive)?;
        Ok(watcher)
    }

    pub fn file_path(&self, name: &str) -> Result<PathBuf> {
        self.path(name)
    }

    pub fn delete(&self, name: &str) -> Result<()> {
        let path = self.path(name)?;
        Session::remove(&path).with_context(|| format!("failed to delete {}", path.display()))?;
        for suffix in ["-wal", "-shm"] {
            let sidecar = PathBuf::from(format!("{}{suffix}", path.display()));
            if sidecar.exists() {
                let _ = std::fs::remove_file(&sidecar);
            }
        }
        self.remove_last_page(&path);
        Ok(())
    }

    /// Moves a project (and any matching external local-source files/folders)
    /// into persisted delete history so deletion can be inspected, restored, or
    /// permanently cleared, returning the trashed item metadata and any oldest
    /// entries evicted past `MAX_TRASH_ENTRIES`.
    pub fn trash(
        &self,
        name: &str,
        external_paths: Vec<PathBuf>,
    ) -> Result<(DeletedProject, Vec<PurgedProject>)> {
        let src = self.path(name)?;
        ensure!(src.exists(), "no project named {name:?} exists");
        let stamp = file_stamp(&src, std::fs::metadata(&src).ok());
        let stats = {
            let mut cache = self.stats_cache.lock();
            cache
                .remove(&src)
                .filter(|(cached_stamp, _)| *cached_stamp == stamp)
                .map(|(_, stats)| stats)
        }
        .unwrap_or_else(|| Session::inspect(&src).unwrap_or_default());

        let id = koharu_scene::Uuid::now_v7().to_string();
        let trash_dir = self.trash_root().join(&id);
        fs_err::create_dir_all(&trash_dir)?;
        let staged_file = format!("{name}.{EXTENSION}");
        let staged_path = trash_dir.join(&staged_file);
        if let Err(error) = Session::rename(&src, &staged_path) {
            let _ = std::fs::remove_dir_all(&trash_dir);
            return Err(error).with_context(|| format!("failed to delete {}", src.display()));
        }
        let shm = PathBuf::from(format!("{}-shm", src.display()));
        if shm.exists() {
            let _ = std::fs::remove_file(&shm);
        }
        let last_page = self.last_page(&src);
        self.remove_last_page(&src);

        let mut external = Vec::new();
        if !external_paths.is_empty() {
            let external_root = trash_dir.join("external");
            for (index, original) in external_paths.into_iter().enumerate() {
                if std::fs::symlink_metadata(&original).is_err() {
                    continue;
                }
                let Some(file_name) = original.file_name() else {
                    continue;
                };
                let slot = external_root.join(index.to_string());
                if let Err(error) = fs_err::create_dir_all(&slot) {
                    tracing::warn!(
                        path = %original.display(),
                        ?error,
                        "failed to prepare trash slot for local source entry"
                    );
                    continue;
                }
                let staged_rel = PathBuf::from("external")
                    .join(index.to_string())
                    .join(file_name);
                let staged = trash_dir.join(&staged_rel);
                match crate::move_entry(&original, &staged) {
                    Ok(()) => external.push(StagedExternal {
                        original,
                        staged_rel,
                    }),
                    Err(error) => tracing::warn!(
                        path = %original.display(),
                        ?error,
                        "failed to stage matching local source entry for undo"
                    ),
                }
            }
        }

        let deleted_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |dur| dur.as_millis() as f64);
        let size_bytes = path_size_bytes(&trash_dir);
        let meta = TrashedMeta {
            id,
            name: name.to_owned(),
            original_path: src,
            staged_file,
            last_page,
            external,
            external_notified: false,
            deleted_at_ms,
            pages: stats.pages,
            completed_pages: stats.completed_pages,
            size_bytes,
        };
        if let Err(error) = write_trash_meta(&trash_dir, &meta) {
            tracing::warn!(project = %meta.name, ?error, "failed to persist trash metadata");
        }
        let entry = TrashedProject { meta, trash_dir };
        let summary = entry.summary();
        let mut evicted = Vec::new();
        {
            let mut trash = self.trash.lock();
            trash.push(entry);
            while trash.len() > MAX_TRASH_ENTRIES {
                let oldest = trash.remove(0);
                let _ = std::fs::remove_dir_all(&oldest.trash_dir);
                if !oldest.meta.external_notified {
                    evicted.push(PurgedProject {
                        id: oldest.meta.id,
                        name: oldest.meta.name,
                        original_path: oldest.meta.original_path,
                    });
                }
            }
        }
        Ok((summary, evicted))
    }

    /// Lists deleted projects kept in delete history, newest first.
    pub fn list_trashed(&self) -> Vec<DeletedProject> {
        self.trash
            .lock()
            .iter()
            .rev()
            .map(TrashedProject::summary)
            .collect()
    }

    /// Restores either the trashed project with `id` or the most recently
    /// deleted project when `id` is `None`.
    pub fn restore(&self, id: Option<&str>) -> Result<Option<RestoredProject>> {
        let (index, entry) = {
            let mut trash = self.trash.lock();
            let index = match id {
                Some(target) => trash.iter().position(|item| item.meta.id == target),
                None => trash.len().checked_sub(1),
            };
            let Some(index) = index else {
                return Ok(None);
            };
            (index, trash.remove(index))
        };

        let restore_slot = |entry: TrashedProject| {
            let mut trash = self.trash.lock();
            let pos = index.min(trash.len());
            trash.insert(pos, entry);
        };

        let restored_name = match self.next_restored_name(&entry.meta.name) {
            Ok(name) => name,
            Err(error) => {
                restore_slot(entry);
                return Err(error);
            }
        };
        let dst = match self.path(&restored_name) {
            Ok(path) => path,
            Err(error) => {
                restore_slot(entry);
                return Err(error);
            }
        };
        let staged_path = entry.staged_path();
        if let Err(error) = Session::rename(&staged_path, &dst) {
            restore_slot(entry);
            return Err(error).with_context(|| format!("failed to restore {}", dst.display()));
        }
        if let Some(page) = entry.meta.last_page {
            self.save_last_page(&dst, page);
        }
        for ext in &entry.meta.external {
            if std::fs::symlink_metadata(&ext.original).is_ok() {
                continue;
            }
            if let Some(parent) = ext.original.parent() {
                let _ = fs_err::create_dir_all(parent);
            }
            let staged = entry.trash_dir.join(&ext.staged_rel);
            if let Err(error) = crate::move_entry(&staged, &ext.original) {
                tracing::warn!(
                    path = %ext.original.display(),
                    ?error,
                    "failed to restore matching local source entry"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&entry.trash_dir);
        let _ = std::fs::remove_dir(self.trash_root());
        Ok(Some(RestoredProject {
            id: entry.meta.id,
            original_name: entry.meta.name,
            name: restored_name,
        }))
    }

    /// Marks trashed entry `id` as having notified external apps and returns
    /// its name and original path once.
    pub fn take_external_notify(&self, id: &str) -> Option<(String, PathBuf)> {
        let mut trash = self.trash.lock();
        let entry = trash.iter_mut().find(|item| item.meta.id == id)?;
        if entry.meta.external_notified {
            return None;
        }
        entry.meta.external_notified = true;
        let _ = write_trash_meta(&entry.trash_dir, &entry.meta);
        Some((entry.meta.name.clone(), entry.meta.original_path.clone()))
    }

    /// Marks every unnotified trashed entry as notified on disk and returns
    /// them so external apps learn of deletions before shutdown without wiping
    /// persisted delete history.
    pub fn take_all_unnotified(&self) -> Vec<PurgedProject> {
        let mut trash = self.trash.lock();
        let mut pending = Vec::new();
        for entry in trash.iter_mut() {
            if !entry.meta.external_notified {
                entry.meta.external_notified = true;
                let _ = write_trash_meta(&entry.trash_dir, &entry.meta);
                pending.push(PurgedProject {
                    id: entry.meta.id.clone(),
                    name: entry.meta.name.clone(),
                    original_path: entry.meta.original_path.clone(),
                });
            }
        }
        pending
    }

    /// Permanently removes a single trashed project by `id` from disk. Returns
    /// `None` if no entry matched, `Some(Some(purged))` if its external
    /// deletion notification had not fired yet, or `Some(None)` if already
    /// notified.
    pub fn purge_trashed(&self, id: &str) -> Option<Option<PurgedProject>> {
        let entry = {
            let mut trash = self.trash.lock();
            let index = trash.iter().position(|item| item.meta.id == id)?;
            trash.remove(index)
        };
        let _ = std::fs::remove_dir_all(&entry.trash_dir);
        let _ = std::fs::remove_dir(self.trash_root());
        let pending = (!entry.meta.external_notified).then_some(PurgedProject {
            id: entry.meta.id,
            name: entry.meta.name,
            original_path: entry.meta.original_path,
        });
        Some(pending)
    }

    /// Permanently removes all trashed projects from disk and returns the count
    /// removed plus any entries whose external deletion notification has not
    /// fired yet.
    pub fn purge_trash(&self) -> (usize, Vec<PurgedProject>) {
        let entries: Vec<TrashedProject> = self.trash.lock().drain(..).collect();
        let removed = entries.len();
        let mut pending = Vec::new();
        for entry in entries {
            let _ = std::fs::remove_dir_all(&entry.trash_dir);
            if !entry.meta.external_notified {
                pending.push(PurgedProject {
                    id: entry.meta.id,
                    name: entry.meta.name,
                    original_path: entry.meta.original_path,
                });
            }
        }
        let trash_root = self.trash_root();
        if trash_root.exists() {
            let _ = std::fs::remove_dir_all(&trash_root);
        }
        (removed, pending)
    }

    fn next_restored_name(&self, name: &str) -> Result<String> {
        if !self.path(name)?.exists() {
            return Ok(name.to_owned());
        }
        for n in 2u32..=9999 {
            let candidate = format!("{name} ({n})");
            if !self.path(&candidate)?.exists() {
                return Ok(candidate);
            }
        }
        bail!("couldn't pick a free project name for {name:?}")
    }

    pub fn rename(&self, from: &str, to: &str) -> Result<()> {
        let to = to.trim();
        let src = self.path(from)?;
        let dst = self.path(to)?;
        if from == to {
            return Ok(());
        }
        ensure!(src.exists(), "no project named {from:?} exists");
        let case_only = from.eq_ignore_ascii_case(to);
        if !case_only && dst.exists() {
            bail!("a project named {to:?} already exists");
        }
        Session::rename(&src, &dst)
            .with_context(|| format!("failed to rename {} to {}", src.display(), dst.display()))?;
        self.rename_last_page(&src, &dst);
        Ok(())
    }

    pub fn duplicate(&self, name: &str, new_name: Option<&str>) -> Result<String> {
        let src = self.path(name)?;
        ensure!(src.exists(), "no project named {name:?} exists");
        let target = match new_name
            .map(str::trim)
            .filter(|candidate| !candidate.is_empty())
        {
            Some(explicit) => {
                let dst = self.path(explicit)?;
                if dst.exists() {
                    bail!("a project named {explicit:?} already exists");
                }
                explicit.to_owned()
            }
            None => self.next_copy_name(name)?,
        };
        let dst = self.path(&target)?;
        Session::duplicate(&src, &dst).with_context(|| {
            format!("failed to duplicate {} to {}", src.display(), dst.display())
        })?;
        Ok(target)
    }

    fn next_copy_name(&self, name: &str) -> Result<String> {
        for n in 1u32..=9999 {
            let candidate = if n == 1 {
                format!("{name} (copy)")
            } else {
                format!("{name} (copy {n})")
            };
            if !self.path(&candidate)?.exists() {
                return Ok(candidate);
            }
        }
        bail!("couldn't pick a free copy name for {name:?}")
    }

    /// Path to `<app_support>/last-pages.json` shared with Better Mangayomi.
    pub fn last_pages_path(&self) -> PathBuf {
        self.root
            .parent()
            .unwrap_or(&self.root)
            .join("last-pages.json")
    }

    /// Reads the last viewed page ID for `project_path` from `last-pages.json`.
    pub fn last_page(&self, project_path: &Path) -> Option<PageId> {
        let _guard = self.last_pages_lock.lock();
        let map = read_last_pages(&self.last_pages_path());
        let key = project_path.to_string_lossy();
        if let Some(id) = map.get(key.as_ref()).and_then(|s| s.parse::<PageId>().ok()) {
            return Some(id);
        }
        let target_stem = project_path.file_stem().and_then(|s| s.to_str())?;
        map.iter().find_map(|(k, v)| {
            let stem = Path::new(k).file_stem().and_then(|s| s.to_str())?;
            (stem == target_stem)
                .then(|| v.parse::<PageId>().ok())
                .flatten()
        })
    }

    /// Persists `page` as the last viewed page for `project_path` in `last-pages.json`.
    pub fn save_last_page(&self, project_path: &Path, page: PageId) {
        let _guard = self.last_pages_lock.lock();
        let tracker = self.last_pages_path();
        let mut map = read_last_pages(&tracker);
        let key = project_path.to_string_lossy().into_owned();
        let value = page.to_string();
        if map.get(&key).is_some_and(|existing| existing == &value) {
            return;
        }
        map.insert(key, value);
        if let Err(error) = write_last_pages(&tracker, &map) {
            tracing::warn!("failed to save last-pages.json: {error:#}");
        }
    }

    /// Removes `project_path` from `last-pages.json`.
    pub fn remove_last_page(&self, project_path: &Path) {
        let _guard = self.last_pages_lock.lock();
        let tracker = self.last_pages_path();
        let mut map = read_last_pages(&tracker);
        let key = project_path.to_string_lossy();
        let target_stem = project_path.file_stem().and_then(|s| s.to_str());
        let before = map.len();
        map.retain(|k, _| {
            if k == key.as_ref() {
                return false;
            }
            if let Some(stem) = target_stem
                && Path::new(k).file_stem().and_then(|s| s.to_str()) == Some(stem)
                && k.ends_with(&format!(".{EXTENSION}"))
            {
                return false;
            }
            true
        });
        if map.len() != before
            && let Err(error) = write_last_pages(&tracker, &map)
        {
            tracing::warn!("failed to prune last-pages.json: {error:#}");
        }
    }

    /// Moves a project's last-page entry when renamed on disk.
    pub fn rename_last_page(&self, from: &Path, to: &Path) {
        let _guard = self.last_pages_lock.lock();
        let tracker = self.last_pages_path();
        let mut map = read_last_pages(&tracker);
        let from_key = from.to_string_lossy().into_owned();
        let to_key = to.to_string_lossy().into_owned();
        if let Some(val) = map.remove(&from_key) {
            map.insert(to_key, val);
            if let Err(error) = write_last_pages(&tracker, &map) {
                tracing::warn!("failed to update last-pages.json on rename: {error:#}");
            }
        }
    }

    /// Drops any cached summary stats for `path` (e.g. after renaming).
    pub fn invalidate_cache(&self, path: &Path) {
        self.stats_cache.lock().remove(path);
    }

    /// Validates and trims a project name so it is a legal filename on every platform.
    pub fn validate_name(name: &str) -> Result<String> {
        let trimmed = name.trim();
        ensure!(!trimmed.is_empty(), "a project name can't be empty");
        let options = OptionsForCheck {
            windows: true,
            truncate: true,
        };
        ensure!(
            sanitize_filename::is_sanitized_with_options(trimmed, options),
            "{trimmed:?} can't be a file name"
        );
        Ok(trimmed.to_owned())
    }

    /// A project's file, for a name that is a file name on every platform.
    fn path(&self, name: &str) -> Result<PathBuf> {
        let valid = Self::validate_name(name)?;
        Ok(self.root.join(format!("{valid}.{EXTENSION}")))
    }
}

fn is_safe_relative(path: &Path) -> bool {
    !path.is_absolute()
        && !path.as_os_str().is_empty()
        && path
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
}

fn path_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| path_size_bytes(&entry.path()))
        .sum()
}

fn write_trash_meta(trash_dir: &Path, meta: &TrashedMeta) -> Result<()> {
    let path = trash_dir.join(TRASH_META_FILE);
    let tmp = trash_dir.join(format!("{TRASH_META_FILE}.tmp"));
    fs_err::write(&tmp, serde_json::to_vec(meta)?)?;
    fs_err::rename(&tmp, &path)?;
    Ok(())
}

fn load_persisted_trash(trash_root: &Path) -> Vec<TrashedProject> {
    let Ok(entries) = std::fs::read_dir(trash_root) else {
        return Vec::new();
    };
    let mut loaded = Vec::new();
    for entry in entries.flatten() {
        let entry_dir = entry.path();
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            let _ = std::fs::remove_file(&entry_dir);
            continue;
        }
        let meta_path = entry_dir.join(TRASH_META_FILE);
        let parsed = std::fs::read_to_string(&meta_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<TrashedMeta>(&raw).ok());
        let Some(mut meta) = parsed else {
            let _ = std::fs::remove_dir_all(&entry_dir);
            continue;
        };
        let staged_rel = Path::new(&meta.staged_file);
        let valid_staged = is_safe_relative(staged_rel)
            && staged_rel.components().count() == 1
            && entry_dir.join(staged_rel).is_file();
        if !valid_staged {
            let _ = std::fs::remove_dir_all(&entry_dir);
            continue;
        }
        meta.external
            .retain(|ext| is_safe_relative(&ext.staged_rel));
        loaded.push(TrashedProject {
            meta,
            trash_dir: entry_dir,
        });
    }
    loaded.sort_by(|a, b| {
        a.meta
            .deleted_at_ms
            .total_cmp(&b.meta.deleted_at_ms)
            .then_with(|| a.meta.id.cmp(&b.meta.id))
    });
    while loaded.len() > MAX_TRASH_ENTRIES {
        let oldest = loaded.remove(0);
        let _ = std::fs::remove_dir_all(&oldest.trash_dir);
    }
    if loaded.is_empty() {
        let _ = std::fs::remove_dir(trash_root);
    }
    loaded
}

fn file_stamp(path: &Path, metadata: Option<std::fs::Metadata>) -> FileStamp {
    let wal_path = PathBuf::from(format!("{}-wal", path.display()));
    let wal_meta = std::fs::metadata(&wal_path).ok();
    FileStamp {
        modified: metadata.as_ref().and_then(|meta| meta.modified().ok()),
        len: metadata.as_ref().map_or(0, std::fs::Metadata::len),
        wal_modified: wal_meta.as_ref().and_then(|meta| meta.modified().ok()),
        wal_len: wal_meta.as_ref().map_or(0, std::fs::Metadata::len),
    }
}

fn is_project_watch_path(path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let lower = file_name.to_ascii_lowercase();
    lower.ends_with(&format!(".{EXTENSION}"))
        || lower.ends_with(&format!(".{EXTENSION}-wal"))
        || lower.ends_with(&format!(".{EXTENSION}-shm"))
        || lower.ends_with(&format!(".{EXTENSION}-journal"))
}

fn should_refresh_projects_event(watched_root: &Path, event: &notify::Event) -> bool {
    if event.need_rescan() {
        return true;
    }
    if matches!(event.kind, EventKind::Access(_)) {
        return false;
    }
    if event.paths.is_empty() {
        return true;
    }
    event
        .paths
        .iter()
        .any(|path| path == watched_root || is_project_watch_path(path))
}

fn sanitized_project_name(raw_stem: &str) -> String {
    let trimmed = raw_stem.trim();
    let check = OptionsForCheck {
        windows: true,
        truncate: true,
    };
    if !trimmed.is_empty() && sanitize_filename::is_sanitized_with_options(trimmed, check) {
        return trimmed.to_owned();
    }
    let sanitized = sanitize_filename::sanitize_with_options(
        trimmed,
        sanitize_filename::Options {
            windows: true,
            truncate: true,
            replacement: "_",
        },
    );
    let sanitized = sanitized.trim().to_owned();
    if sanitized.is_empty() {
        "Untitled".to_owned()
    } else {
        sanitized
    }
}

fn read_last_pages(path: &Path) -> std::collections::BTreeMap<String, String> {
    let Ok(raw) = fs_err::read_to_string(path) else {
        return std::collections::BTreeMap::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

fn write_last_pages(
    path: &Path,
    map: &std::collections::BTreeMap<String, String>,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs_err::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs_err::write(&tmp, serde_json::to_vec(map)?)?;
    fs_err::rename(&tmp, path)?;
    Ok(())
}

/// What a new project holds, and a file from before projects held their own
/// styles takes: Preferences' styles, as a new InDesign document takes the
/// styles made with none open.
fn preferred() -> Result<Meta> {
    let config: RendererConfig = koharu_config::get()?;
    let mut meta = Meta::default();
    for (kernel, faces) in config.styles {
        meta.styles.insert(kernel, faces.into_iter().collect());
    }
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn opening_older_project_updates_modified_ms_and_sorts_first() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = Library::new(dir.path().to_path_buf())?;
        drop(library.create("older")?);
        drop(library.create("newer")?);

        let older_path = library.file_path("older")?;
        let past = SystemTime::now() - Duration::from_secs(120);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&older_path)?
            .set_modified(past)?;

        let before = library.list_summaries(|_| None)?;
        assert_eq!(before[0].name, "newer");
        assert_eq!(before[1].name, "older");
        let older_before_ms = before[1].modified_ms;

        // Opening the older project without editing it updates mtime and brings it to the top.
        let session = library.open("older")?;
        drop(session);

        let after = library.list_summaries(|_| None)?;
        assert_eq!(after[0].name, "older");
        assert!(after[0].modified_ms > older_before_ms);
        Ok(())
    }

    #[test]
    fn persists_renames_and_clears_last_viewed_page() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = Library::new(dir.path().join("projects"))?;
        drop(library.create("sample")?);
        let path = library.file_path("sample")?;
        let page = PageId(koharu_scene::Uuid::from_u128(42));

        assert_eq!(library.last_page(&path), None);
        library.save_last_page(&path, page);
        assert_eq!(library.last_page(&path), Some(page));

        library.rename("sample", "renamed")?;
        let renamed_path = library.file_path("renamed")?;
        assert_eq!(library.last_page(&renamed_path), Some(page));

        library.delete("renamed")?;
        assert_eq!(library.last_page(&renamed_path), None);
        Ok(())
    }

    #[test]
    fn watch_notifies_on_external_project_file_and_ignores_reads_and_unrelated_files() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let library = Library::new(dir.path().join("projects"))?;
        let root = fs_err::canonicalize(library.root())?;

        // Unit filter checks: ignore Access events and unrelated files, accept .khr and sidecars.
        let mut access = notify::Event::new(EventKind::Access(notify::event::AccessKind::Read));
        access.paths.push(root.join("External.khr"));
        assert!(!should_refresh_projects_event(&root, &access));

        let mut ds_store = notify::Event::new(EventKind::Create(notify::event::CreateKind::File));
        ds_store.paths.push(root.join(".DS_Store"));
        assert!(!should_refresh_projects_event(&root, &ds_store));

        let mut created = notify::Event::new(EventKind::Create(notify::event::CreateKind::File));
        created.paths.push(root.join("External.khr"));
        assert!(should_refresh_projects_event(&root, &created));

        let mut wal = notify::Event::new(EventKind::Modify(notify::event::ModifyKind::Data(
            notify::event::DataChange::Any,
        )));
        wal.paths.push(root.join("External.khr-wal"));
        assert!(should_refresh_projects_event(&root, &wal));

        // Live OS watcher check: creating a .khr file in the projects folder triggers the callback.
        let (tx, rx) = std::sync::mpsc::channel();
        let _watcher = library.watch(move || {
            let _ = tx.send(());
        })?;
        drop(library.create("FromAnymeX")?);
        rx.recv_timeout(Duration::from_secs(5))
            .expect("watcher should notify when a new .khr file is created");
        Ok(())
    }

    #[test]
    fn trashes_and_restores_project_with_mtime_last_page_and_external_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = Library::new(dir.path().join("projects"))?;
        drop(library.create("Mashiro")?);
        let project_path = library.file_path("Mashiro")?;
        let past = SystemTime::now() - Duration::from_secs(3600);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&project_path)?
            .set_modified(past)?;
        let before_mtime = std::fs::metadata(&project_path)?.modified()?;

        let page = PageId(koharu_scene::Uuid::from_u128(99));
        library.save_last_page(&project_path, page);

        let external_dir = dir.path().join("external");
        fs_err::create_dir_all(&external_dir)?;
        let ext_cbz = external_dir.join("Mashiro.cbz");
        let ext_folder = external_dir.join("Mashiro (Koharu)");
        fs_err::write(&ext_cbz, b"cbz-bytes")?;
        fs_err::create_dir_all(&ext_folder)?;
        fs_err::write(ext_folder.join("001.jpg"), b"img-bytes")?;

        let (deleted, evicted) =
            library.trash("Mashiro", vec![ext_cbz.clone(), ext_folder.clone()])?;
        assert!(evicted.is_empty());
        assert_eq!(deleted.name, "Mashiro");
        assert!(!project_path.exists());
        assert!(!ext_cbz.exists());
        assert!(!ext_folder.exists());
        assert_eq!(library.last_page(&project_path), None);
        assert!(library.list_summaries(|_| None)?.is_empty());
        assert_eq!(library.list_trashed().len(), 1);

        let restored = library
            .restore(Some(&deleted.id))?
            .expect("trashed project should restore");
        assert_eq!(restored.name, "Mashiro");
        assert_eq!(restored.original_name, "Mashiro");
        assert!(project_path.exists());
        assert_eq!(fs_err::read(&ext_cbz)?, b"cbz-bytes");
        assert_eq!(fs_err::read(ext_folder.join("001.jpg"))?, b"img-bytes");
        assert_eq!(library.last_page(&project_path), Some(page));
        assert!(library.list_trashed().is_empty());
        assert_eq!(std::fs::metadata(&project_path)?.modified()?, before_mtime);
        assert_eq!(library.list_summaries(|_| None)?.len(), 1);
        Ok(())
    }

    #[test]
    fn restores_lifo_and_avoids_overwriting_name_collisions() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = Library::new(dir.path().join("projects"))?;
        drop(library.create("First")?);
        drop(library.create("Second")?);

        let (first, _) = library.trash("First", Vec::new())?;
        let (second, _) = library.trash("Second", Vec::new())?;
        let trashed = library.list_trashed();
        assert_eq!(trashed[0].id, second.id);
        assert_eq!(trashed[1].id, first.id);

        // Recreate "Second" before undoing so restore picks a unique name instead of overwriting.
        drop(library.create("Second")?);
        let restored_second = library.restore(None)?.expect("latest trash should restore");
        assert_eq!(restored_second.original_name, "Second");
        assert_eq!(restored_second.name, "Second (2)");
        assert!(library.exists("Second")?);
        assert!(library.exists("Second (2)")?);

        let restored_first = library
            .restore(None)?
            .expect("previous trash should restore");
        assert_eq!(restored_first.name, "First");
        assert!(library.exists("First")?);
        assert!(library.restore(None)?.is_none());
        Ok(())
    }

    #[test]
    fn purge_trash_cleans_disk_and_returns_unnotified_entries() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let library = Library::new(dir.path().join("projects"))?;
        drop(library.create("One")?);
        drop(library.create("Two")?);

        let (one, _) = library.trash("One", Vec::new())?;
        let (two, _) = library.trash("Two", Vec::new())?;
        assert!(library.take_external_notify(&one.id).is_some());
        assert!(library.take_external_notify(&one.id).is_none());

        let (removed, pending) = library.purge_trash();
        assert_eq!(removed, 2);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, two.id);
        assert!(library.list_trashed().is_empty());
        assert!(!library.root().join(".trash").exists());
        Ok(())
    }

    #[test]
    fn persists_delete_history_across_restarts_and_supports_selective_restore_and_purge()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let projects_root = dir.path().join("projects");
        let external_dir = dir.path().join("external");
        fs_err::create_dir_all(&external_dir)?;
        let ext_file = external_dir.join("Alpha.cbz");
        fs_err::write(&ext_file, b"archive-data")?;

        let (alpha, beta, gamma) = {
            let library = Library::new(projects_root.clone())?;
            drop(library.create("Alpha")?);
            drop(library.create("Beta")?);
            drop(library.create("Gamma")?);

            let (alpha, _) = library.trash("Alpha", vec![ext_file.clone()])?;
            let (beta, _) = library.trash("Beta", Vec::new())?;
            let (gamma, _) = library.trash("Gamma", Vec::new())?;
            assert!(alpha.size_bytes > 0);
            assert!(beta.size_bytes > 0);

            // Simulate shutdown notification without wiping delete history.
            let notified = library.take_all_unnotified();
            assert_eq!(notified.len(), 3);
            assert!(library.take_all_unnotified().is_empty());
            (alpha, beta, gamma)
        };

        // Leave an orphan directory without meta.json to verify startup cleanup.
        let orphan = projects_root.join(".trash").join("orphan-entry");
        fs_err::create_dir_all(&orphan)?;
        fs_err::write(orphan.join("broken.khr"), b"stale")?;

        // Reopen Library and verify persisted delete history is loaded newest-first.
        let reopened = Library::new(projects_root)?;
        assert!(!orphan.exists());
        let listed = reopened.list_trashed();
        assert_eq!(listed.len(), 3);
        assert_eq!(listed[0].id, gamma.id);
        assert_eq!(listed[1].id, beta.id);
        assert_eq!(listed[2].id, alpha.id);
        assert!(reopened.take_all_unnotified().is_empty());

        // Selectively restore the oldest entry (Alpha) while leaving Gamma and Beta trashed.
        let restored = reopened
            .restore(Some(&alpha.id))?
            .expect("chosen history entry should restore");
        assert_eq!(restored.name, "Alpha");
        assert!(reopened.exists("Alpha")?);
        assert_eq!(fs_err::read(&ext_file)?, b"archive-data");
        assert_eq!(reopened.list_trashed().len(), 2);

        // Permanently purge a single entry (Beta) while keeping Gamma restorable.
        assert!(matches!(reopened.purge_trashed(&beta.id), Some(None)));
        assert!(reopened.purge_trashed(&beta.id).is_none());
        let remaining = reopened.list_trashed();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, gamma.id);

        let restored_gamma = reopened
            .restore(Some(&gamma.id))?
            .expect("remaining entry should restore");
        assert_eq!(restored_gamma.name, "Gamma");
        assert!(reopened.list_trashed().is_empty());
        assert!(!reopened.root().join(".trash").exists());
        Ok(())
    }
}

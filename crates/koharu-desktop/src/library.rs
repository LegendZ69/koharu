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
use serde::Serialize;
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
}

impl Library {
    pub fn new(root: PathBuf) -> Result<Self> {
        fs_err::create_dir_all(&root)?;
        Ok(Self {
            root,
            stats_cache: Mutex::new(HashMap::new()),
            last_pages_lock: Mutex::new(()),
        })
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

    /// A project's file, for a name that is a file name on every platform.
    fn path(&self, name: &str) -> Result<PathBuf> {
        ensure!(!name.trim().is_empty(), "a project name can't be empty");
        let options = OptionsForCheck {
            windows: true,
            truncate: true,
        };
        ensure!(
            sanitize_filename::is_sanitized_with_options(name, options),
            "{name:?} can't be a file name"
        );
        Ok(self.root.join(format!("{name}.{EXTENSION}")))
    }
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
}

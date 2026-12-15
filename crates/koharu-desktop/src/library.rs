//! The projects the start view lists: `.khr` files in one folder.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, bail, ensure};
use koharu_renderer::RendererConfig;
use koharu_scene::{EXTENSION, Meta, ProjectFileStats, Session};
use parking_lot::Mutex;
use sanitize_filename::OptionsForCheck;
use serde::Serialize;
use specta::Type;

use crate::legacy;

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

type CachedStats = (Option<SystemTime>, u64, ProjectFileStats);

/// The projects folder.
pub struct Library {
    root: PathBuf,
    stats_cache: Mutex<HashMap<PathBuf, CachedStats>>,
}

impl Library {
    pub fn new(root: PathBuf) -> Result<Self> {
        fs_err::create_dir_all(&root)?;
        let library = Self {
            root,
            stats_cache: Mutex::new(HashMap::new()),
        };
        library.migrate_legacy();
        Ok(library)
    }

    /// Converts any legacy `.khrproj` folders inside `self.root` into `.khr` files.
    pub fn migrate_legacy(&self) -> usize {
        let meta = preferred().unwrap_or_default();
        legacy::migrate_directory(&self.root, &meta)
    }

    /// Converts an external legacy `.khrproj` folder into a managed `.khr` file
    /// inside `self.root` (without altering the source folder) and opens it.
    pub fn import_legacy_dir(&self, legacy_dir: &Path) -> Result<(String, Session)> {
        let raw_stem = legacy_dir
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled");
        let base = legacy::sanitized_project_name(raw_stem);
        let name = if !self.path(&base)?.exists() {
            base
        } else {
            self.next_imported_name(&base)?
        };
        let dest = self.path(&name)?;
        let meta = preferred()?;
        legacy::convert_legacy_project(legacy_dir, &dest, meta.clone())?;
        let session = Session::open(&dest, meta)
            .with_context(|| format!("failed to open converted project {}", dest.display()))?;
        Ok((name, session))
    }

    /// The projects' names, the last changed first; two changed at once in
    /// name order, numbers by value.
    #[cfg(test)]
    pub fn list(&self) -> Result<Vec<String>> {
        self.migrate_legacy();
        let mut projects: Vec<(Option<SystemTime>, String)> = fs_err::read_dir(&self.root)?
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
            .filter_map(|entry| {
                let path = entry.path();
                let name = path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case(EXTENSION))
                    .then(|| Some(path.file_stem()?.to_str()?.to_owned()))
                    .flatten()?;
                let changed = entry.metadata().and_then(|metadata| metadata.modified());
                Some((changed.ok(), name))
            })
            .collect();
        projects.sort_by(|(a_changed, a), (b_changed, b)| {
            b_changed
                .cmp(a_changed)
                .then_with(|| alphanumeric_sort::compare_str(a, b))
        });
        Ok(projects.into_iter().map(|(_, name)| name).collect())
    }

    /// Lists managed projects with modification time, translation progress,
    /// and export status. Closed files are inspected without loading tiles or
    /// blobs and cached by `(mtime, size)`; open projects read in-memory stats
    /// through `open_stats`.
    pub fn list_summaries(
        &self,
        open_stats: impl Fn(&str) -> Option<ProjectFileStats>,
    ) -> Result<Vec<ProjectSummary>> {
        self.migrate_legacy();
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
            let metadata = entry.metadata().ok();
            let modified = metadata.as_ref().and_then(|meta| meta.modified().ok());
            let file_len = metadata.as_ref().map_or(0, |meta| meta.len());
            let stats = if let Some(live) = open_stats(&name) {
                live
            } else {
                let cached = self
                    .stats_cache
                    .lock()
                    .get(&path)
                    .filter(|(m, len, _)| *m == modified && *len == file_len)
                    .map(|(_, _, stats)| *stats);
                if let Some(stats) = cached {
                    stats
                } else {
                    match Session::inspect(&path) {
                        Ok(stats) => {
                            self.stats_cache
                                .lock()
                                .insert(path, (modified, file_len, stats));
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
        let base = legacy::sanitized_project_name(raw_base);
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

    /// The project file at `path`, in this folder or not.
    pub fn load(&self, path: &Path) -> Result<Session> {
        Session::open(path, preferred()?)
            .with_context(|| format!("failed to open {}", path.display()))
    }

    pub fn exists(&self, name: &str) -> Result<bool> {
        Ok(self.path(name)?.try_exists()?)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn file_path(&self, name: &str) -> Result<PathBuf> {
        self.path(name)
    }

    pub fn delete(&self, name: &str) -> Result<()> {
        let path = self.path(name)?;
        Session::remove(&path).with_context(|| format!("failed to delete {}", path.display()))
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
            .with_context(|| format!("failed to rename {} to {}", src.display(), dst.display()))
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

    fn next_imported_name(&self, name: &str) -> Result<String> {
        for n in 1u32..=9999 {
            let candidate = if n == 1 {
                format!("{name} (imported)")
            } else {
                format!("{name} (imported {n})")
            };
            if !self.path(&candidate)?.exists() {
                return Ok(candidate);
            }
        }
        bail!("couldn't pick a free import name for {name:?}")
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

//! The projects the start view lists: `.khr` files in one folder.

use std::{
    path::{Path, PathBuf},
    time::SystemTime,
};

use anyhow::{Context as _, Result, bail, ensure};
use koharu_renderer::RendererConfig;
use koharu_scene::{EXTENSION, Meta, Session};
use sanitize_filename::OptionsForCheck;

use crate::legacy;

/// The projects folder.
pub struct Library {
    root: PathBuf,
}

impl Library {
    pub fn new(root: PathBuf) -> Result<Self> {
        fs_err::create_dir_all(&root)?;
        let library = Self { root };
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

    /// The project `name`, created when there's none.
    pub fn open_or_create(&self, name: &str) -> Result<Session> {
        if self.exists(name)? {
            self.open(name)
        } else {
            self.create(name)
        }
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

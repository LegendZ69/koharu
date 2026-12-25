//! Build metadata, GitHub commit/release history checks, and in-app updates
//! for both the fork (`LegendZ69/koharu`, `better-koharu`) and upstream
//! (`koharu-rs/koharu`, `main`).

use std::{
    collections::HashMap,
    io::{BufRead as _, BufReader, Read as _, Write as _},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, LazyLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use flate2::read::GzDecoder;
use futures::StreamExt as _;
use reqwest::StatusCode;
use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use specta::Type;
use tar::Archive;
use tauri::{AppHandle, Runtime, ipc::Channel};
use tauri_plugin_updater::UpdaterExt as _;
use tokio::sync::{Mutex, Notify};
use url::Url;

const USER_AGENT: &str = concat!("Koharu/", env!("CARGO_PKG_VERSION"));
const FORK_OWNER: &str = "LegendZ69";
const FORK_REPO: &str = "koharu";
const FORK_BRANCH: &str = "better-koharu";
const UPSTREAM_OWNER: &str = "koharu-rs";
const UPSTREAM_REPO: &str = "koharu";
const UPSTREAM_BRANCH: &str = "main";
const UPSTREAM_PUBKEY: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IEQ1QjAxQjRENzYxOTE1MDYKUldRR0ZSbDJUUnV3MWFXN09pNjhoRmNMSTV2Ylh3Wm9CZHhiRE01RVZtYXFLWVd4Vi9SbkE4QnUK";
const CACHE_TTL: Duration = Duration::from_secs(120);
const PARALLEL_DOWNLOAD_MIN_BYTES: u64 = 4 * 1024 * 1024;
const PARALLEL_DOWNLOAD_CONCURRENCY: usize = 6;
const MAX_CACHED_UPDATES: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub enum RepoKind {
    Fork,
    Upstream,
}

impl RepoKind {
    const fn owner_repo(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Fork => (FORK_OWNER, FORK_REPO, FORK_BRANCH),
            Self::Upstream => (UPSTREAM_OWNER, UPSTREAM_REPO, UPSTREAM_BRANCH),
        }
    }

    fn slug(self) -> String {
        let (owner, repo, _) = self.owner_repo();
        format!("{owner}/{repo}")
    }

    fn html_url(self) -> String {
        let (owner, repo, branch) = self.owner_repo();
        format!("https://github.com/{owner}/{repo}/tree/{branch}")
    }
}

#[derive(Clone, Debug, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct BuildInfo {
    pub version: String,
    pub commit: Option<String>,
    pub short_commit: Option<String>,
    pub branch: Option<String>,
    pub commit_date: Option<String>,
    pub commit_message: Option<String>,
    pub upstream_base_commit: Option<String>,
    pub dirty: bool,
    pub target: Option<String>,
    pub bundle_type: Option<String>,
    pub can_install_in_app: bool,
    pub is_dev: bool,
    /// Local git checkout directory if this binary was built from source and still exists.
    pub workspace_dir: Option<String>,
    /// Whether local git fetch/pull/changelog operations are available.
    pub has_local_git: bool,
    /// Live HEAD commit in `workspace_dir` (may be ahead of the compiled-in `commit` after sync).
    pub local_commit: Option<String>,
    pub local_short_commit: Option<String>,
    pub local_branch: Option<String>,
    pub local_upstream_base_commit: Option<String>,
    pub local_dirty: bool,
    /// True when the local git checkout's HEAD differs from the compiled-in build commit.
    pub local_ahead_of_build: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct DiffFile {
    pub filename: String,
    pub previous_filename: Option<String>,
    pub status: String,
    pub additions: u32,
    pub deletions: u32,
    pub changes: u32,
    pub patch: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct CommitDetail {
    pub commit: CommitInfo,
    pub additions: u32,
    pub deletions: u32,
    pub total_changes: u32,
    pub files: Vec<DiffFile>,
    pub truncated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ChangelogDetails {
    pub repo: RepoKind,
    pub base_ref: String,
    pub head_ref: String,
    pub status: CommitComparisonStatus,
    pub ahead_by: u32,
    pub behind_by: u32,
    pub total_commits: u32,
    pub commits: Vec<CommitInfo>,
    pub releases: Vec<ReleaseEntry>,
    pub files: Vec<DiffFile>,
    pub truncated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub enum LocalSyncStatus {
    Updated,
    UpToDate,
    SkippedDirty,
    Conflict,
}

#[derive(Clone, Debug, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct LocalUpdateResult {
    pub status: LocalSyncStatus,
    pub updated: bool,
    pub summary: String,
    pub previous_commit: Option<String>,
    pub new_commit: Option<String>,
    pub remote_commit: Option<String>,
    pub needs_rebuild: bool,
}

#[derive(Clone, Debug, Serialize, Type)]
#[serde(tag = "event", content = "data", rename_all = "camelCase")]
pub enum LocalRebuildEvent {
    Stage { message: String },
    Finished,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct CommitInfo {
    pub sha: String,
    pub short_sha: String,
    pub message: String,
    pub body: Option<String>,
    pub author: String,
    pub date: String,
    pub url: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub enum CommitComparisonStatus {
    UpToDate,
    Behind,
    Ahead,
    Diverged,
    Unknown,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct CommitCheck {
    pub latest: CommitInfo,
    pub status: CommitComparisonStatus,
    pub behind_by: Option<u32>,
    pub ahead_by: Option<u32>,
    pub compare_url: Option<String>,
    pub recent_commits: Vec<CommitInfo>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub enum InstallMethod {
    TauriUpdater,
    DirectAsset,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size: u64,
    pub digest: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ReleaseEntry {
    pub repo: RepoKind,
    pub tag_name: String,
    pub name: String,
    pub version: Option<String>,
    pub target_commitish: Option<String>,
    pub body: Option<String>,
    pub prerelease: bool,
    pub published_at: Option<String>,
    pub html_url: String,
    pub is_newer_semver: bool,
    pub is_current: bool,
    pub is_update_candidate: bool,
    pub manifest_url: Option<String>,
    pub asset: Option<ReleaseAsset>,
    pub install_method: Option<InstallMethod>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct RepoUpdateInfo {
    pub repo: RepoKind,
    pub slug: String,
    pub branch: String,
    pub html_url: String,
    pub commit_check: Option<CommitCheck>,
    pub latest_release: Option<ReleaseEntry>,
    pub releases: Vec<ReleaseEntry>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct UpdateOverview {
    pub build: BuildInfo,
    pub fork: RepoUpdateInfo,
    pub upstream: RepoUpdateInfo,
    pub checked_at_ms: f64,
}

#[derive(Clone, Debug, Serialize, Type)]
#[serde(tag = "event", content = "data", rename_all = "camelCase")]
pub enum UpdateDownloadEvent {
    Started {
        #[serde(rename = "contentLength")]
        content_length: Option<u64>,
    },
    Progress {
        #[serde(rename = "chunkLength")]
        chunk_length: usize,
    },
    Installing,
    Finished,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BundleKind {
    App,
    Nsis,
    Msi,
    AppImage,
    Deb,
    Rpm,
}

impl BundleKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::App => "app",
            Self::Nsis => "nsis",
            Self::Msi => "msi",
            Self::AppImage => "appimage",
            Self::Deb => "deb",
            Self::Rpm => "rpm",
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssetFormat {
    MacAppDeltaTarGz,
    MacAppTarGz,
    MacDmg,
    MacZip,
    WindowsNsis,
    WindowsMsi,
    WindowsZip,
    LinuxAppImageTarGz,
    LinuxAppImage,
    LinuxDeb,
    LinuxRpm,
}

#[derive(Default)]
struct InFlightDownload {
    downloaded: AtomicU64,
    total: AtomicU64,
    completed: AtomicBool,
    done: Notify,
}

#[derive(Default)]
pub struct UpdateManager {
    cache: Mutex<Option<CachedOverview>>,
    assets: Mutex<HashMap<(RepoKind, String), CachedRelease>>,
    inflight: Arc<Mutex<HashMap<String, Arc<InFlightDownload>>>>,
}

struct CachedOverview {
    fetched_at: std::time::Instant,
    overview: UpdateOverview,
}

#[derive(Clone)]
struct CachedRelease {
    manifest_url: Option<String>,
    asset: Option<(ReleaseAsset, AssetFormat)>,
    standalone_asset: Option<(ReleaseAsset, AssetFormat)>,
    install_method: Option<InstallMethod>,
}

impl UpdateManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn overview<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        force: bool,
    ) -> Result<UpdateOverview> {
        if !force {
            let cached = self.cache.lock().await;
            if let Some(entry) = cached.as_ref()
                && entry.fetched_at.elapsed() < CACHE_TTL
            {
                return Ok(entry.overview.clone());
            }
        }

        let build = current_build_info(handle);
        let client = github_client()?;
        let fork_pubkey = fork_updater_pubkey(handle);
        let upstream_pubkey = upstream_updater_pubkey(handle);

        let (fork, upstream) = tokio::join!(
            fetch_repo_info(
                &client,
                RepoKind::Fork,
                &build,
                fork_pubkey.as_deref(),
                build.commit.as_deref()
            ),
            fetch_upstream_info(&client, &build, Some(upstream_pubkey.as_str()))
        );

        let mut asset_map = HashMap::new();
        for repo_info in [&fork, &upstream] {
            for release in &repo_info.releases {
                let format = release
                    .asset
                    .as_ref()
                    .and_then(|asset| classify_asset(&asset.name, std::env::consts::OS));
                let asset = release.asset.clone().zip(format);
                let standalone_asset = asset
                    .as_ref()
                    .filter(|(_, fmt)| *fmt != AssetFormat::MacAppDeltaTarGz)
                    .cloned();
                asset_map.insert(
                    (repo_info.repo, release.tag_name.clone()),
                    CachedRelease {
                        manifest_url: release.manifest_url.clone(),
                        asset,
                        standalone_asset,
                        install_method: release.install_method,
                    },
                );
            }
        }
        *self.assets.lock().await = asset_map;

        // Silently pre-download a newer fork release asset in the background on
        // packaged builds so clicking "Update" swaps & relaunches immediately.
        #[cfg(not(test))]
        if build.can_install_in_app
            && !build.is_dev
            && let Some(candidate) = fork.latest_release.as_ref()
            && candidate.is_update_candidate
            && let Some(asset) = candidate.asset.clone()
        {
            let inflight = Arc::clone(&self.inflight);
            let tag = candidate.tag_name.clone();
            tokio::spawn(async move {
                let _ = download_asset_cached(&inflight, RepoKind::Fork, &tag, &asset, None).await;
            });
        }

        let checked_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as f64;
        let overview = UpdateOverview {
            build,
            fork,
            upstream,
            checked_at_ms,
        };
        *self.cache.lock().await = Some(CachedOverview {
            fetched_at: std::time::Instant::now(),
            overview: overview.clone(),
        });
        Ok(overview)
    }

    pub async fn install<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        repo: RepoKind,
        tag_name: String,
        on_event: Channel<UpdateDownloadEvent>,
    ) -> Result<bool> {
        let build = current_build_info(handle);
        ensure!(
            build.can_install_in_app,
            "in-app installation is only supported in packaged builds"
        );

        let cached = {
            let guard = self.assets.lock().await;
            guard.get(&(repo, tag_name.clone())).cloned()
        };

        let cached = match cached {
            Some(entry) => entry,
            None => fetch_single_release(handle, repo, &tag_name, &build).await?,
        };

        let pubkey = match repo {
            RepoKind::Fork => fork_updater_pubkey(handle),
            RepoKind::Upstream => Some(upstream_updater_pubkey(handle)),
        };

        // Prefer a verified macOS CEF-compatible delta asset over the full
        // Tauri updater archive when available (typically 5-8x smaller).
        let prefer_delta = matches!(cached.asset, Some((_, AssetFormat::MacAppDeltaTarGz)));

        if !prefer_delta
            && cached.install_method == Some(InstallMethod::TauriUpdater)
            && let (Some(manifest_url), Some(pubkey)) = (cached.manifest_url.as_ref(), pubkey)
        {
            match install_via_tauri_updater(handle, manifest_url, &pubkey, &on_event).await {
                Ok(true) => return Ok(!cfg!(windows)),
                Ok(false) => {
                    // Manifest had no target for this bundle; fall back to direct asset only if no
                    // signature failure occurred.
                }
                Err(error) => {
                    if is_missing_target_error(&error) && cached.asset.is_some() {
                        tracing::warn!(
                            "Tauri updater manifest missing target for {repo:?} {tag_name}, falling back to direct release asset: {error:#}"
                        );
                    } else {
                        return Err(error);
                    }
                }
            }
        }

        let (asset, format) = cached
            .asset
            .context("no compatible installer asset was found for this platform")?;
        let inflight = Arc::clone(&self.inflight);
        install_direct_asset(handle, &inflight, repo, &asset, format, &tag_name, &on_event).await
    }

    /// Downloads a compatible release asset in-app (for unpackaged/local builds
    /// or saving an installer) with streamed progress and SHA-256 verification.
    /// Returns the saved local path.
    pub async fn download_release_asset<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        repo: RepoKind,
        tag_name: String,
        on_event: Channel<UpdateDownloadEvent>,
    ) -> Result<String> {
        let build = current_build_info(handle);
        let cached = {
            let guard = self.assets.lock().await;
            guard.get(&(repo, tag_name.clone())).cloned()
        };
        let cached = match cached {
            Some(entry) if entry.standalone_asset.is_some() => entry,
            _ => fetch_single_release(handle, repo, &tag_name, &build).await?,
        };
        let (asset, _format) = cached
            .standalone_asset
            .or(cached.asset)
            .context("no compatible release asset was found for this platform")?;

        let dest_dir = dirs::download_dir()
            .or_else(dirs::home_dir)
            .unwrap_or_else(std::env::temp_dir);
        let safe_name = Path::new(&asset.name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("koharu-update.bin");
        let dest_path = dest_dir.join(safe_name);

        let inflight = Arc::clone(&self.inflight);
        let cached_path =
            download_asset_cached(&inflight, repo, &tag_name, &asset, Some(&on_event)).await?;
        let _ = on_event.send(UpdateDownloadEvent::Installing);
        fs_err::copy(&cached_path, &dest_path)
            .with_context(|| format!("failed to save {}", dest_path.display()))?;
        let _ = on_event.send(UpdateDownloadEvent::Finished);
        Ok(dest_path.to_string_lossy().into_owned())
    }

    /// Fetches the full in-app changelog between `base_ref` and `head_ref` for `repo`:
    /// intermediate release notes, every commit, and changed files with unified diffs.
    pub async fn changelog<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        repo: RepoKind,
        base_ref: Option<String>,
        head_ref: Option<String>,
    ) -> Result<ChangelogDetails> {
        let build = current_build_info(handle);
        let (owner, name, branch) = repo.owner_repo();
        let head = head_ref
            .as_deref()
            .and_then(non_empty)
            .unwrap_or_else(|| branch.to_owned());
        let base = base_ref
            .as_deref()
            .and_then(non_empty)
            .or_else(|| match repo {
                RepoKind::Fork => build.commit.clone(),
                RepoKind::Upstream => build.upstream_base_commit.clone(),
            })
            .unwrap_or_else(|| format!("v{}", build.version));

        let client = github_client()?;
        let pubkey = match repo {
            RepoKind::Fork => fork_updater_pubkey(handle),
            RepoKind::Upstream => Some(upstream_updater_pubkey(handle)),
        };

        let compare_url =
            format!("https://api.github.com/repos/{owner}/{name}/compare/{base}...{head}");
        let releases_url =
            format!("https://api.github.com/repos/{owner}/{name}/releases?per_page=50");

        let (compare_res, releases_res) = tokio::join!(
            github_get_json::<GitHubCompareFull>(&client, &compare_url),
            github_get_json::<Vec<GitHubRelease>>(&client, &releases_url),
        );

        let bundle = detect_bundle_kind();
        let current_ver = Version::parse(&build.version).ok();
        let has_pubkey = pubkey.is_some();

        let all_releases: Vec<ReleaseEntry> = match releases_res {
            Ok(raw) => raw
                .into_iter()
                .filter(|r| !r.draft)
                .map(|release| {
                    build_release_entry(
                        repo,
                        release,
                        &build,
                        current_ver.as_ref(),
                        None,
                        has_pubkey,
                        std::env::consts::OS,
                        std::env::consts::ARCH,
                        bundle,
                    )
                })
                .collect(),
            Err(_) => Vec::new(),
        };

        let filtered_releases: Vec<ReleaseEntry> = {
            let newer: Vec<ReleaseEntry> = all_releases
                .iter()
                .filter(|r| r.is_newer_semver || r.is_update_candidate)
                .cloned()
                .collect();
            if !newer.is_empty() {
                newer
            } else {
                all_releases.into_iter().take(5).collect()
            }
        };

        match compare_res {
            Ok(cmp) => {
                let status = parse_compare_status(&cmp.status);
                let commits: Vec<CommitInfo> = cmp
                    .commits
                    .into_iter()
                    .rev()
                    .map(CommitInfo::from)
                    .collect();
                let (files, files_truncated) = cap_diff_files(cmp.files);
                let truncated = files_truncated || (cmp.total_commits as usize) > commits.len();
                Ok(ChangelogDetails {
                    repo,
                    base_ref: base,
                    head_ref: head,
                    status,
                    ahead_by: cmp.ahead_by,
                    behind_by: cmp.behind_by,
                    total_commits: cmp.total_commits,
                    commits,
                    releases: filtered_releases,
                    files,
                    truncated,
                })
            }
            Err((_, github_err)) => {
                if let Some(dir) = build.workspace_dir.as_deref()
                    && let Ok(local) =
                        local_git_changelog(Path::new(dir), repo, &base, &head, filtered_releases)
                {
                    return Ok(local);
                }
                Err(github_err)
            }
        }
    }

    /// Fetches a single commit's full message, stats, and per-file unified diffs in-app.
    pub async fn commit_detail<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        repo: RepoKind,
        sha: String,
    ) -> Result<CommitDetail> {
        let sha = sha.trim().to_owned();
        ensure!(is_commit_sha(&sha), "invalid commit SHA");
        let build = current_build_info(handle);
        let client = github_client()?;
        let (owner, name, _) = repo.owner_repo();
        let url = format!("https://api.github.com/repos/{owner}/{name}/commits/{sha}");
        match github_get_json::<GitHubCommitDetail>(&client, &url).await {
            Ok(detail) => {
                let commit = CommitInfo::from(GitHubCommitItem {
                    sha: detail.sha,
                    html_url: detail.html_url,
                    commit: detail.commit,
                    author: detail.author,
                });
                let (files, truncated) = cap_diff_files(detail.files);
                Ok(CommitDetail {
                    commit,
                    additions: detail.stats.additions,
                    deletions: detail.stats.deletions,
                    total_changes: detail.stats.total,
                    files,
                    truncated,
                })
            }
            Err((_, github_err)) => {
                if let Some(dir) = build.workspace_dir.as_deref()
                    && let Ok(local) = local_git_commit_detail(Path::new(dir), repo, &sha)
                {
                    return Ok(local);
                }
                Err(github_err)
            }
        }
    }

    /// Loads additional paginated releases from GitHub without leaving the app.
    pub async fn load_more_releases<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        repo: RepoKind,
        page: u32,
    ) -> Result<Vec<ReleaseEntry>> {
        let build = current_build_info(handle);
        let client = github_client()?;
        let (owner, name, _) = repo.owner_repo();
        let url = format!(
            "https://api.github.com/repos/{owner}/{name}/releases?per_page=15&page={}",
            page.max(1)
        );
        let raw = github_get_json::<Vec<GitHubRelease>>(&client, &url)
            .await
            .map_err(|(_, err)| err)?;
        let bundle = detect_bundle_kind();
        let current_ver = Version::parse(&build.version).ok();
        let has_pubkey = match repo {
            RepoKind::Fork => fork_updater_pubkey(handle).is_some(),
            RepoKind::Upstream => true,
        };
        let entries: Vec<ReleaseEntry> = raw
            .into_iter()
            .filter(|r| !r.draft)
            .map(|release| {
                build_release_entry(
                    repo,
                    release,
                    &build,
                    current_ver.as_ref(),
                    None,
                    has_pubkey,
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    bundle,
                )
            })
            .collect();
        let mut assets = self.assets.lock().await;
        for release in &entries {
            let format = release
                .asset
                .as_ref()
                .and_then(|asset| classify_asset(&asset.name, std::env::consts::OS));
            let asset = release.asset.clone().zip(format);
            let standalone_asset = asset
                .as_ref()
                .filter(|(_, fmt)| *fmt != AssetFormat::MacAppDeltaTarGz)
                .cloned();
            assets.insert(
                (repo, release.tag_name.clone()),
                CachedRelease {
                    manifest_url: release.manifest_url.clone(),
                    asset,
                    standalone_asset,
                    install_method: release.install_method,
                },
            );
        }
        Ok(entries)
    }

    /// Loads additional paginated commits from GitHub without leaving the app.
    pub async fn load_more_commits(&self, repo: RepoKind, page: u32) -> Result<Vec<CommitInfo>> {
        let client = github_client()?;
        let (owner, name, branch) = repo.owner_repo();
        let url = format!(
            "https://api.github.com/repos/{owner}/{name}/commits?sha={branch}&per_page=25&page={}",
            page.max(1)
        );
        let raw = github_get_json::<Vec<GitHubCommitItem>>(&client, &url)
            .await
            .map_err(|(_, err)| err)?;
        Ok(raw.into_iter().map(CommitInfo::from).collect())
    }

    /// Fetches `origin` or `upstream` in a local source checkout and fast-forwards
    /// or merges the remote branch when the working tree is clean.
    pub async fn sync_local_repo<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        repo: RepoKind,
    ) -> Result<LocalUpdateResult> {
        let build = current_build_info(handle);
        let dir = build
            .workspace_dir
            .clone()
            .context("this build is not running from a local git checkout")?;
        let built_commit = build.commit.clone();
        let remote = match repo {
            RepoKind::Fork => "origin",
            RepoKind::Upstream => "upstream",
        };
        let (_, _, branch) = repo.owner_repo();
        let result = tokio::task::spawn_blocking(move || -> Result<LocalUpdateResult> {
            let root = Path::new(&dir);
            let prev_full = run_git(root, &["rev-parse", "HEAD"])
                .ok()
                .map(|s| s.trim().to_owned());
            let prev = prev_full
                .as_deref()
                .map(|sha| sha.chars().take(7).collect::<String>());
            let current_branch = run_git(root, &["rev-parse", "--abbrev-ref", "HEAD"])
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "HEAD".to_owned());
            let target = format!("{remote}/{branch}");
            let refspec = format!("+refs/heads/{branch}:refs/remotes/{remote}/{branch}");
            run_git(root, &["fetch", remote, "--tags", &refspec])
                .with_context(|| format!("git fetch {remote} {branch} failed"))?;
            let remote_full = run_git(root, &["rev-parse", &target])
                .ok()
                .map(|s| s.trim().to_owned());
            let remote_short = remote_full
                .as_deref()
                .map(|sha| sha.chars().take(7).collect::<String>());

            let already_merged = run_git(root, &["merge-base", "--is-ancestor", &target, "HEAD"])
                .is_ok();
            let build_differs = |head_sha: Option<&str>| {
                matches!(
                    (built_commit.as_deref(), head_sha),
                    (Some(b), Some(h)) if !sha_matches(b, h)
                )
            };

            if already_merged {
                let needs_rebuild = build_differs(prev_full.as_deref());
                let summary = if needs_rebuild {
                    format!(
                        "Local repository is already up to date with {target} ({}), ahead of the running build. Rebuild to apply.",
                        prev.as_deref().unwrap_or(&target)
                    )
                } else {
                    format!(
                        "Already up to date with {target} ({}).",
                        remote_short.as_deref().unwrap_or(&target)
                    )
                };
                return Ok(LocalUpdateResult {
                    status: LocalSyncStatus::UpToDate,
                    updated: false,
                    summary,
                    previous_commit: prev.clone(),
                    new_commit: prev,
                    remote_commit: remote_short,
                    needs_rebuild,
                });
            }

            let dirty = !run_git(root, &["status", "--porcelain", "--untracked-files=no"])
                .unwrap_or_default()
                .trim()
                .is_empty();
            if dirty {
                return Ok(LocalUpdateResult {
                    status: LocalSyncStatus::SkippedDirty,
                    updated: false,
                    summary: format!(
                        "Fetched {target} ({}), but working tree has uncommitted tracked changes so merging was skipped. Commit or stash local changes first.",
                        remote_short.as_deref().unwrap_or(&target)
                    ),
                    previous_commit: prev.clone(),
                    new_commit: prev,
                    remote_commit: remote_short,
                    needs_rebuild: false,
                });
            }

            let ff = run_git(root, &["merge", "--ff-only", &target]);
            let merged = if ff.is_ok() {
                Ok("Fast-forwarded")
            } else {
                match run_git(root, &["merge", "--no-edit", &target]) {
                    Ok(_) => Ok("Merged"),
                    Err(err) => {
                        let _ = run_git(root, &["merge", "--abort"]);
                        Err(err)
                    }
                }
            };

            let after_full = run_git(root, &["rev-parse", "HEAD"])
                .ok()
                .map(|s| s.trim().to_owned());
            let after = after_full
                .as_deref()
                .map(|sha| sha.chars().take(7).collect::<String>());

            match merged {
                Ok(verb) if prev_full != after_full => Ok(LocalUpdateResult {
                    status: LocalSyncStatus::Updated,
                    updated: true,
                    summary: format!(
                        "{verb} {target} ({}) into {current_branch} ({}). Rebuild the app to run the updated code.",
                        remote_short.as_deref().unwrap_or(&target),
                        after.as_deref().unwrap_or(&target)
                    ),
                    previous_commit: prev,
                    new_commit: after,
                    remote_commit: remote_short,
                    needs_rebuild: true,
                }),
                Ok(_) => {
                    let needs_rebuild = build_differs(after_full.as_deref());
                    Ok(LocalUpdateResult {
                        status: LocalSyncStatus::UpToDate,
                        updated: false,
                        summary: format!("Already up to date with {target}."),
                        previous_commit: prev,
                        new_commit: after,
                        remote_commit: remote_short,
                        needs_rebuild,
                    })
                }
                Err(_) => Ok(LocalUpdateResult {
                    status: LocalSyncStatus::Conflict,
                    updated: false,
                    summary: format!(
                        "Fetched {target} ({}), but automatic merge into {current_branch} had conflicts and was aborted. Resolve conflicts in git and rebuild.",
                        remote_short.as_deref().unwrap_or(&target)
                    ),
                    previous_commit: prev,
                    new_commit: after,
                    remote_commit: remote_short,
                    needs_rebuild: false,
                }),
            }
        })
        .await??;
        *self.cache.lock().await = None;
        Ok(result)
    }

    /// Optionally syncs `repo` in the local checkout, then runs `scripts/rebuild-install.sh`
    /// in-app to build and replace the current macOS `.app` bundle, streaming progress stages.
    pub async fn rebuild_local_app<R: Runtime>(
        &self,
        handle: &AppHandle<R>,
        repo: Option<RepoKind>,
        on_event: Channel<LocalRebuildEvent>,
    ) -> Result<bool> {
        let build = current_build_info(handle);
        let dir = build
            .workspace_dir
            .clone()
            .context("this build is not running from a local git checkout")?;

        if let Some(target_repo) = repo {
            let _ = on_event.send(LocalRebuildEvent::Stage {
                message: format!("Syncing {} in local repository…", target_repo.slug()),
            });
            let sync = self.sync_local_repo(handle, target_repo).await?;
            match sync.status {
                LocalSyncStatus::SkippedDirty | LocalSyncStatus::Conflict => {
                    bail!("{}", sync.summary);
                }
                LocalSyncStatus::Updated | LocalSyncStatus::UpToDate => {}
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = (dir, on_event);
            bail!("in-app source rebuild is currently supported on macOS");
        }

        #[cfg(target_os = "macos")]
        {
            let script = Path::new(&dir).join("scripts").join("rebuild-install.sh");
            ensure!(
                script.is_file(),
                "rebuild script not found at {}",
                script.display()
            );

            let (app_name, bundle_id, install_dir) = detect_macos_bundle_target();
            let _ = on_event.send(LocalRebuildEvent::Stage {
                message: format!("Rebuilding {app_name} from local checkout…"),
            });

            let on_event_clone = on_event.clone();
            tokio::task::spawn_blocking(move || -> Result<()> {
                let mut child = Command::new("/bin/bash")
                    .current_dir(&dir)
                    .arg(&script)
                    .args([
                        "--no-sync",
                        "--app-name",
                        &app_name,
                        "--bundle-id",
                        &bundle_id,
                        "--install-dir",
                        &install_dir,
                    ])
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .context("failed to launch rebuild-install.sh")?;

                let stdout = child.stdout.take();
                let stderr = child.stderr.take();

                let stderr_handle = std::thread::spawn(move || -> Vec<String> {
                    let mut tail = Vec::new();
                    if let Some(err) = stderr {
                        for line in BufReader::new(err).lines().map_while(std::result::Result::ok) {
                            let trimmed = line.trim();
                            if !trimmed.is_empty() {
                                tail.push(trimmed.to_owned());
                                if tail.len() > 25 {
                                    tail.remove(0);
                                }
                            }
                        }
                    }
                    tail
                });

                let mut stdout_tail = Vec::new();
                if let Some(out) = stdout {
                    for line in BufReader::new(out).lines().map_while(std::result::Result::ok) {
                        let trimmed = line.trim();
                        if let Some(stage) = trimmed.strip_prefix("==>") {
                            let msg = stage.trim();
                            if !msg.is_empty() {
                                let _ = on_event_clone.send(LocalRebuildEvent::Stage {
                                    message: msg.to_owned(),
                                });
                            }
                        }
                        if !trimmed.is_empty() {
                            stdout_tail.push(trimmed.to_owned());
                            if stdout_tail.len() > 20 {
                                stdout_tail.remove(0);
                            }
                        }
                    }
                }

                let status = child.wait().context("failed waiting for rebuild script")?;
                let stderr_tail = stderr_handle.join().unwrap_or_default();
                if !status.success() {
                    let detail = if !stderr_tail.is_empty() {
                        stderr_tail.join("\n")
                    } else {
                        stdout_tail.join("\n")
                    };
                    bail!("rebuild failed ({status}):\n{detail}");
                }
                Ok(())
            })
            .await??;

            *self.cache.lock().await = None;
            let _ = on_event.send(LocalRebuildEvent::Finished);
            Ok(true)
        }
    }
}

#[cfg(target_os = "macos")]
fn detect_macos_bundle_target() -> (String, String, String) {
    let default_name = "Better Koharu".to_owned();
    let default_bundle_id = "Koharu.Better".to_owned();
    let default_dir = "/Applications".to_owned();

    let Ok(exe) = std::env::current_exe() else {
        return (default_name, default_bundle_id, default_dir);
    };
    let Some(app_bundle) = exe.ancestors().find(|ancestor| {
        ancestor
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
    }) else {
        return (default_name, default_bundle_id, default_dir);
    };

    let mut app_name = app_bundle
        .file_stem()
        .and_then(|s| s.to_str())
        .map(ToOwned::to_owned)
        .unwrap_or(default_name);
    let install_dir = app_bundle
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or(default_dir);
    let plist_path = app_bundle.join("Contents").join("Info");
    let mut bundle_id = Command::new("/usr/bin/defaults")
        .arg("read")
        .arg(&plist_path)
        .arg("CFBundleIdentifier")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| non_empty(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or(default_bundle_id);

    // Upgrade legacy Better Koharu GCP installs in place into Better Koharu.
    if app_name == "Better Koharu GCP" || bundle_id == "Koharu.Better.GCP" {
        app_name = "Better Koharu".to_owned();
        bundle_id = "Koharu.Better".to_owned();
    }

    (app_name, bundle_id, install_dir)
}

fn non_empty(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn detect_bundle_kind() -> Option<BundleKind> {
    #[cfg(target_os = "macos")]
    {
        let exe = std::env::current_exe().ok()?;
        let is_bundle = exe.ancestors().any(|ancestor| {
            ancestor
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
        });
        is_bundle.then_some(BundleKind::App)
    }

    #[cfg(not(target_os = "macos"))]
    {
        use tauri::utils::platform::{BundleType, bundle_type};
        match bundle_type()? {
            BundleType::Nsis => Some(BundleKind::Nsis),
            BundleType::Msi => Some(BundleKind::Msi),
            BundleType::AppImage => Some(BundleKind::AppImage),
            BundleType::Deb => Some(BundleKind::Deb),
            BundleType::Rpm => Some(BundleKind::Rpm),
            BundleType::App => Some(BundleKind::App),
            _ => None,
        }
    }
}

pub fn current_build_info<R: Runtime>(handle: &AppHandle<R>) -> BuildInfo {
    let version = handle.package_info().version.to_string();
    let commit = non_empty(env!("KOHARU_GIT_COMMIT"));
    let short_commit = non_empty(env!("KOHARU_GIT_SHORT_COMMIT"))
        .or_else(|| commit.as_deref().map(|sha| sha.chars().take(7).collect()));
    let bundle = detect_bundle_kind();
    let target = tauri_plugin_updater::target().map(|base| match bundle {
        Some(kind) => format!("{base}-{}", kind.as_str()),
        None => base,
    });

    let workspace_dir = non_empty(env!("KOHARU_WORKSPACE_DIR")).filter(|dir| {
        let p = Path::new(dir);
        p.is_dir() && p.join(".git").exists()
    });
    let has_local_git = workspace_dir.is_some();

    let (
        local_commit,
        local_short_commit,
        local_branch,
        local_upstream_base_commit,
        local_dirty,
    ) = match workspace_dir.as_deref() {
        Some(dir) => {
            let root = Path::new(dir);
            let head = run_git(root, &["rev-parse", "HEAD"])
                .ok()
                .and_then(|s| non_empty(&s));
            let short = head
                .as_deref()
                .map(|sha| sha.chars().take(7).collect::<String>());
            let branch = run_git(root, &["rev-parse", "--abbrev-ref", "HEAD"])
                .ok()
                .and_then(|s| non_empty(&s));
            let base = run_git(root, &["merge-base", "HEAD", "upstream/main"])
                .ok()
                .and_then(|s| non_empty(&s));
            let dirty = !run_git(root, &["status", "--porcelain", "--untracked-files=no"])
                .unwrap_or_default()
                .trim()
                .is_empty();
            (head, short, branch, base, dirty)
        }
        None => (None, None, None, None, false),
    };
    let local_ahead_of_build = matches!(
        (commit.as_deref(), local_commit.as_deref()),
        (Some(built), Some(local)) if !sha_matches(built, local)
    );

    BuildInfo {
        version,
        commit,
        short_commit,
        branch: non_empty(env!("KOHARU_GIT_BRANCH")),
        commit_date: non_empty(env!("KOHARU_GIT_COMMIT_DATE")),
        commit_message: non_empty(env!("KOHARU_GIT_COMMIT_MESSAGE")),
        upstream_base_commit: non_empty(env!("KOHARU_UPSTREAM_BASE_COMMIT")),
        dirty: env!("KOHARU_GIT_DIRTY") == "true",
        target,
        bundle_type: bundle.map(|kind| kind.as_str().to_owned()),
        can_install_in_app: bundle.is_some(),
        is_dev: cfg!(debug_assertions),
        workspace_dir,
        has_local_git,
        local_commit,
        local_short_commit,
        local_branch,
        local_upstream_base_commit,
        local_dirty,
        local_ahead_of_build,
    }
}

fn updater_plugin_config<R: Runtime>(handle: &AppHandle<R>) -> Option<(Vec<String>, String)> {
    let raw = handle.config().plugins.0.get("updater")?;
    let endpoints = raw
        .get("endpoints")?
        .as_array()?
        .iter()
        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
        .collect::<Vec<_>>();
    let pubkey = raw.get("pubkey")?.as_str()?.to_owned();
    Some((endpoints, pubkey))
}

fn fork_updater_pubkey<R: Runtime>(handle: &AppHandle<R>) -> Option<String> {
    if let Some(key) = option_env!("KOHARU_FORK_UPDATER_PUBKEY").and_then(non_empty) {
        return Some(key);
    }
    let (endpoints, pubkey) = updater_plugin_config(handle)?;
    let configured_for_fork = endpoints
        .iter()
        .any(|url| url.contains(&format!("{FORK_OWNER}/{FORK_REPO}")));
    configured_for_fork.then_some(pubkey)
}

fn upstream_updater_pubkey<R: Runtime>(handle: &AppHandle<R>) -> String {
    if let Some((endpoints, pubkey)) = updater_plugin_config(handle)
        && endpoints
            .iter()
            .any(|url| url.contains(&format!("{UPSTREAM_OWNER}/{UPSTREAM_REPO}")))
    {
        return pubkey;
    }
    UPSTREAM_PUBKEY.to_owned()
}

fn github_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(20))
        .build()?)
}

fn download_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(20))
        .build()?)
}

#[derive(Deserialize)]
struct GitHubCommitItem {
    sha: String,
    html_url: String,
    commit: GitHubCommitInner,
    author: Option<GitHubUser>,
}

#[derive(Deserialize)]
struct GitHubCommitInner {
    message: String,
    #[serde(default)]
    author: Option<GitHubCommitAuthor>,
    #[serde(default)]
    committer: Option<GitHubCommitAuthor>,
}

#[derive(Deserialize)]
struct GitHubCommitAuthor {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    date: Option<String>,
}

#[derive(Deserialize)]
struct GitHubUser {
    #[serde(default)]
    login: Option<String>,
}

#[derive(Deserialize)]
struct GitHubCompare {
    status: String,
    ahead_by: u32,
    behind_by: u32,
    html_url: String,
}

#[derive(Deserialize)]
struct GitHubDiffFile {
    filename: String,
    #[serde(default)]
    previous_filename: Option<String>,
    #[serde(default)]
    status: String,
    #[serde(default)]
    additions: u32,
    #[serde(default)]
    deletions: u32,
    #[serde(default)]
    changes: u32,
    #[serde(default)]
    patch: Option<String>,
}

#[derive(Deserialize)]
struct GitHubCompareFull {
    status: String,
    ahead_by: u32,
    behind_by: u32,
    #[serde(default)]
    total_commits: u32,
    #[serde(default)]
    commits: Vec<GitHubCommitItem>,
    #[serde(default)]
    files: Vec<GitHubDiffFile>,
}

#[derive(Default, Deserialize)]
struct GitHubCommitStats {
    #[serde(default)]
    additions: u32,
    #[serde(default)]
    deletions: u32,
    #[serde(default)]
    total: u32,
}

#[derive(Deserialize)]
struct GitHubCommitDetail {
    sha: String,
    html_url: String,
    commit: GitHubCommitInner,
    #[serde(default)]
    author: Option<GitHubUser>,
    #[serde(default)]
    stats: GitHubCommitStats,
    #[serde(default)]
    files: Vec<GitHubDiffFile>,
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    target_commitish: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    published_at: Option<String>,
    html_url: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Clone, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    size: u64,
    #[serde(default)]
    digest: Option<String>,
}

impl From<GitHubCommitItem> for CommitInfo {
    fn from(item: GitHubCommitItem) -> Self {
        let mut lines = item.commit.message.lines();
        let message = lines.next().unwrap_or("").trim().to_owned();
        let rest = lines
            .filter(|line| {
                let lower = line.trim_start().to_ascii_lowercase();
                !lower.starts_with("signed-off-by:")
                    && !lower.starts_with("co-authored-by:")
                    && !lower.starts_with("reviewed-by:")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let body = non_empty(&rest);
        let author = item
            .commit
            .author
            .as_ref()
            .and_then(|a| a.name.as_deref())
            .and_then(non_empty)
            .or_else(|| item.author.and_then(|u| u.login))
            .unwrap_or_default();
        let date = item
            .commit
            .committer
            .as_ref()
            .and_then(|c| c.date.as_deref())
            .or_else(|| item.commit.author.as_ref().and_then(|a| a.date.as_deref()))
            .unwrap_or_default()
            .to_owned();
        let short_sha = item.sha.chars().take(7).collect();
        Self {
            sha: item.sha,
            short_sha,
            message,
            body,
            author,
            date,
            url: item.html_url,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct DiskCacheEntry {
    etag: String,
    body: String,
}

fn etag_cache_path() -> Option<PathBuf> {
    dirs::cache_dir().map(|dir| dir.join("koharu").join("github-api-cache.json"))
}

fn load_disk_etag_cache() -> HashMap<String, (String, Vec<u8>)> {
    let Some(path) = etag_cache_path() else {
        return HashMap::new();
    };
    let Ok(bytes) = std::fs::read(path) else {
        return HashMap::new();
    };
    let Ok(entries) = serde_json::from_slice::<HashMap<String, DiskCacheEntry>>(&bytes) else {
        return HashMap::new();
    };
    entries
        .into_iter()
        .map(|(url, entry)| (url, (entry.etag, entry.body.into_bytes())))
        .collect()
}

fn persist_disk_etag_cache(cache: &HashMap<String, (String, Vec<u8>)>) {
    let Some(path) = etag_cache_path() else {
        return;
    };
    let entries: HashMap<String, DiskCacheEntry> = cache
        .iter()
        .filter_map(|(url, (etag, bytes))| {
            std::str::from_utf8(bytes).ok().map(|body| {
                (
                    url.clone(),
                    DiskCacheEntry {
                        etag: etag.clone(),
                        body: body.to_owned(),
                    },
                )
            })
        })
        .collect();
    let Ok(payload) = serde_json::to_vec(&entries) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, payload).is_ok() {
        let _ = std::fs::rename(tmp, path);
    }
}

/// Per-URL ETag + cached raw JSON body (persisted to disk) so conditional 304 responses cost zero
/// GitHub rate limit across restarts, and cached responses serve as stale fallback if rate-limited.
static ETAG_CACHE: LazyLock<parking_lot::Mutex<HashMap<String, (String, Vec<u8>)>>> =
    LazyLock::new(|| parking_lot::Mutex::new(load_disk_etag_cache()));

#[derive(Default)]
struct GitHubTokenState {
    token: Option<String>,
    checked_at: Option<Instant>,
}

/// Cached GitHub auth token resolved from `GITHUB_TOKEN`, `GH_TOKEN`, `gh auth token`,
/// `~/.config/gh/hosts.yml`, or `git credential fill` (macOS Keychain / Git Credential Manager).
static GITHUB_TOKEN_CACHE: LazyLock<parking_lot::Mutex<GitHubTokenState>> =
    LazyLock::new(Default::default);

const TOKEN_RETRY_INTERVAL: Duration = Duration::from_secs(60);

fn parse_gh_hosts_oauth_token(text: &str) -> Option<String> {
    let mut in_github = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            in_github = trimmed.starts_with("github.com:");
            continue;
        }
        if in_github && let Some(rest) = trimmed.strip_prefix("oauth_token:") {
            let token = rest.trim().trim_matches(['"', '\'']).trim();
            if !token.is_empty() {
                return Some(token.to_owned());
            }
        }
    }
    None
}

fn read_git_credential_github_token() -> Option<String> {
    for bin in [
        "git",
        "/usr/bin/git",
        "/opt/homebrew/bin/git",
        "/usr/local/bin/git",
    ] {
        let Ok(mut child) = Command::new(bin)
            .args(["credential", "fill"])
            .env("GIT_TERMINAL_PROMPT", "0")
            .env("GCM_INTERACTIVE", "never")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(b"protocol=https\nhost=github.com\n\n");
        }
        let Ok(output) = child.wait_with_output() else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            if let Some(password) = line.strip_prefix("password=") {
                let token = password.trim();
                if !token.is_empty() {
                    return Some(token.to_owned());
                }
            }
        }
        // git ran successfully but had no stored credential; no need to retry other binaries.
        return None;
    }
    None
}

fn resolve_github_token() -> Option<String> {
    if let Ok(token) = std::env::var("GITHUB_TOKEN").or_else(|_| std::env::var("GH_TOKEN"))
        && !token.trim().is_empty()
    {
        return Some(token.trim().to_owned());
    }

    let mut gh_bins: Vec<PathBuf> = vec![
        PathBuf::from("gh"),
        PathBuf::from("/opt/homebrew/bin/gh"),
        PathBuf::from("/usr/local/bin/gh"),
    ];
    if let Some(home) = dirs::home_dir() {
        gh_bins.push(home.join(".local/bin/gh"));
    }
    for bin in gh_bins {
        if let Ok(output) = Command::new(&bin).args(["auth", "token"]).output()
            && output.status.success()
        {
            let token = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }

    if let Some(config_dir) = dirs::config_dir()
        && let Ok(text) = std::fs::read_to_string(config_dir.join("gh").join("hosts.yml"))
        && let Some(token) = parse_gh_hosts_oauth_token(&text)
    {
        return Some(token);
    }
    if let Some(home) = dirs::home_dir()
        && let Ok(text) = std::fs::read_to_string(home.join(".config/gh/hosts.yml"))
        && let Some(token) = parse_gh_hosts_oauth_token(&text)
    {
        return Some(token);
    }

    read_git_credential_github_token()
}

fn github_token() -> Option<String> {
    let mut state = GITHUB_TOKEN_CACHE.lock();
    if let Some(token) = state.token.as_ref() {
        return Some(token.clone());
    }
    if state
        .checked_at
        .is_some_and(|at| at.elapsed() < TOKEN_RETRY_INTERVAL)
    {
        return None;
    }
    let resolved = resolve_github_token();
    state.token = resolved.clone();
    state.checked_at = Some(Instant::now());
    resolved
}

fn invalidate_github_token() {
    let mut state = GITHUB_TOKEN_CACHE.lock();
    state.token = None;
    state.checked_at = Some(Instant::now());
}

fn push_unique_error(errors: &mut Vec<String>, message: String) {
    if !errors.iter().any(|existing| existing == &message) {
        errors.push(message);
    }
}

fn is_rate_limited(status: StatusCode, detail: &str, remaining_zero: bool) -> bool {
    status == StatusCode::TOO_MANY_REQUESTS
        || (status == StatusCode::FORBIDDEN
            && (remaining_zero || detail.to_ascii_lowercase().contains("rate limit")))
}

fn rate_limit_error(reset_epoch: Option<u64>) -> anyhow::Error {
    let wait_hint = reset_epoch.and_then(|epoch| {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
        let secs = epoch.saturating_sub(now);
        let mins = secs.div_ceil(60).max(1);
        Some(format!(" Resets in ~{mins} min."))
    });
    anyhow!(
        "GitHub API rate limit exceeded.{} Sign in with `gh auth login`, store GitHub credentials in git keychain, or set GITHUB_TOKEN to raise the limit to 5,000 req/hr.",
        wait_hint.as_deref().unwrap_or("")
    )
}

async fn github_get_json<T: for<'de> Deserialize<'de>>(
    client: &reqwest::Client,
    url: &str,
) -> std::result::Result<T, (Option<StatusCode>, anyhow::Error)> {
    let cached_etag = ETAG_CACHE.lock().get(url).map(|(etag, _)| etag.clone());
    let mut use_token = github_token();

    for attempt in 0..2 {
        let mut req = client
            .get(url)
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28");
        if let Some(etag) = cached_etag.as_deref() {
            req = req.header("If-None-Match", etag);
        }
        if let Some(token) = use_token.as_deref() {
            req = req.bearer_auth(token);
        }
        let response = req.send().await.map_err(|e| (None, e.into()))?;
        let status = response.status();
        if status == StatusCode::UNAUTHORIZED && use_token.is_some() && attempt == 0 {
            invalidate_github_token();
            use_token = None;
            continue;
        }
        if status == StatusCode::NOT_MODIFIED {
            let cached_bytes = ETAG_CACHE.lock().get(url).map(|(_, bytes)| bytes.clone());
            if let Some(bytes) = cached_bytes {
                return serde_json::from_slice::<T>(&bytes).map_err(|e| (Some(status), e.into()));
            }
        }
        if !status.is_success() {
            let remaining_zero = response
                .headers()
                .get("x-ratelimit-remaining")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.trim() == "0");
            let reset_epoch = response
                .headers()
                .get("x-ratelimit-reset")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<u64>().ok());
            let text = response.text().await.unwrap_or_default();
            let detail = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| v.get("message").and_then(|m| m.as_str()).map(str::to_owned))
                .unwrap_or(text);
            if is_rate_limited(status, &detail, remaining_zero) {
                let stale = ETAG_CACHE.lock().get(url).map(|(_, bytes)| bytes.clone());
                if let Some(bytes) = stale
                    && let Ok(parsed) = serde_json::from_slice::<T>(&bytes)
                {
                    return Ok(parsed);
                }
                return Err((Some(status), rate_limit_error(reset_epoch)));
            }
            return Err((
                Some(status),
                anyhow!("GitHub API error ({status}): {detail}"),
            ));
        }
        let etag = response
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let bytes = response
            .bytes()
            .await
            .map_err(|e| (Some(status), e.into()))?;
        if let Some(etag) = etag {
            let mut cache = ETAG_CACHE.lock();
            if cache.len() > 128 {
                cache.clear();
            }
            cache.insert(url.to_owned(), (etag, bytes.to_vec()));
            persist_disk_etag_cache(&cache);
        }
        return serde_json::from_slice::<T>(&bytes).map_err(|e| (Some(status), e.into()));
    }

    Err((None, anyhow!("GitHub API request failed")))
}

async fn fetch_upstream_info(
    client: &reqwest::Client,
    build: &BuildInfo,
    pubkey: Option<&str>,
) -> RepoUpdateInfo {
    let mut info = fetch_repo_info(
        client,
        RepoKind::Upstream,
        build,
        pubkey,
        build.upstream_base_commit.as_deref(),
    )
    .await;

    if build.upstream_base_commit.is_none()
        && let Some(commit_check) = info.commit_check.as_mut()
        && commit_check.status == CommitComparisonStatus::Unknown
        && let Some(base_sha) = info
            .releases
            .iter()
            .find(|r| r.version.as_deref() == Some(build.version.as_str()))
            .and_then(|r| r.target_commitish.as_deref())
            .filter(|sha| is_commit_sha(sha))
            .map(ToOwned::to_owned)
        && let Ok(updated) = compare_commits(
            client,
            RepoKind::Upstream,
            &base_sha,
            &commit_check.recent_commits,
            build.workspace_dir.as_deref().map(Path::new),
        )
        .await
    {
        *commit_check = updated;
    }

    info
}

async fn fetch_repo_info(
    client: &reqwest::Client,
    repo: RepoKind,
    build: &BuildInfo,
    pubkey: Option<&str>,
    reference_sha: Option<&str>,
) -> RepoUpdateInfo {
    let (owner, name, branch) = repo.owner_repo();
    let commits_url =
        format!("https://api.github.com/repos/{owner}/{name}/commits?sha={branch}&per_page=20");
    let releases_url = format!("https://api.github.com/repos/{owner}/{name}/releases?per_page=15");

    let (commits_res, releases_res) = tokio::join!(
        github_get_json::<Vec<GitHubCommitItem>>(client, &commits_url),
        github_get_json::<Vec<GitHubRelease>>(client, &releases_url),
    );

    let mut errors = Vec::new();
    let commits = match commits_res {
        Ok(items) => items.into_iter().map(CommitInfo::from).collect::<Vec<_>>(),
        Err((_, err)) => {
            push_unique_error(&mut errors, err.to_string());
            Vec::new()
        }
    };

    let workspace_path = build.workspace_dir.as_deref().map(Path::new);
    let mut commit_check = if !commits.is_empty() {
        match reference_sha {
            Some(sha) => match compare_commits(client, repo, sha, &commits, workspace_path).await {
                Ok(check) => Some(check),
                Err(err) => {
                    push_unique_error(&mut errors, err.to_string());
                    commits.first().cloned().map(|latest| CommitCheck {
                        latest,
                        status: CommitComparisonStatus::Unknown,
                        behind_by: None,
                        ahead_by: None,
                        compare_url: None,
                        recent_commits: commits.clone(),
                    })
                }
            },
            None => commits.first().cloned().map(|latest| CommitCheck {
                latest,
                status: CommitComparisonStatus::Unknown,
                behind_by: None,
                ahead_by: None,
                compare_url: None,
                recent_commits: commits.clone(),
            }),
        }
    } else {
        None
    };

    if commit_check.is_none()
        && let Some(dir) = workspace_path
        && let Ok(local) = local_git_recent_commits(dir, repo, reference_sha)
    {
        commit_check = Some(local);
        errors.clear();
    }

    let raw_releases = match releases_res {
        Ok(items) => items,
        Err((_, err)) => {
            if commit_check.is_none() {
                push_unique_error(&mut errors, err.to_string());
            }
            Vec::new()
        }
    };

    let current_semver = Version::parse(build.version.trim_start_matches('v')).ok();
    let bundle = detect_bundle_kind();
    let releases = raw_releases
        .into_iter()
        .filter(|release| !release.draft)
        .map(|release| {
            build_release_entry(
                repo,
                release,
                build,
                current_semver.as_ref(),
                commit_check.as_ref(),
                pubkey.is_some(),
                std::env::consts::OS,
                std::env::consts::ARCH,
                bundle,
            )
        })
        .collect::<Vec<_>>();
    let latest_release = select_latest_release(&releases);

    RepoUpdateInfo {
        repo,
        slug: repo.slug(),
        branch: branch.to_owned(),
        html_url: repo.html_url(),
        commit_check,
        latest_release,
        releases,
        error: (!errors.is_empty()).then(|| errors.join("; ")),
    }
}

async fn compare_commits(
    client: &reqwest::Client,
    repo: RepoKind,
    reference_sha: &str,
    recent_commits: &[CommitInfo],
    workspace_dir: Option<&Path>,
) -> Result<CommitCheck> {
    let latest = recent_commits
        .first()
        .cloned()
        .context("remote branch returned no commits")?;
    let (owner, name, branch) = repo.owner_repo();

    if sha_matches(reference_sha, &latest.sha) {
        return Ok(CommitCheck {
            latest,
            status: CommitComparisonStatus::UpToDate,
            behind_by: Some(0),
            ahead_by: Some(0),
            compare_url: None,
            recent_commits: recent_commits.to_vec(),
        });
    }

    if let Some(pos) = recent_commits
        .iter()
        .position(|commit| sha_matches(reference_sha, &commit.sha))
    {
        return Ok(CommitCheck {
            latest,
            status: CommitComparisonStatus::Behind,
            behind_by: Some(pos as u32),
            ahead_by: Some(0),
            compare_url: Some(format!(
                "https://github.com/{owner}/{name}/compare/{reference_sha}...{branch}"
            )),
            recent_commits: recent_commits.to_vec(),
        });
    }

    let compare_url =
        format!("https://api.github.com/repos/{owner}/{name}/compare/{reference_sha}...{branch}");
    match github_get_json::<GitHubCompare>(client, &compare_url).await {
        Ok(compare) => {
            let (status, behind_by, ahead_by) = match compare.status.as_str() {
                "identical" => (CommitComparisonStatus::UpToDate, Some(0), Some(0)),
                "ahead" => (
                    CommitComparisonStatus::Behind,
                    Some(compare.ahead_by),
                    Some(compare.behind_by),
                ),
                "behind" => (
                    CommitComparisonStatus::Ahead,
                    Some(compare.ahead_by),
                    Some(compare.behind_by),
                ),
                "diverged" => (
                    CommitComparisonStatus::Diverged,
                    Some(compare.ahead_by),
                    Some(compare.behind_by),
                ),
                _ => (CommitComparisonStatus::Unknown, None, None),
            };
            Ok(CommitCheck {
                latest,
                status,
                behind_by,
                ahead_by,
                compare_url: Some(compare.html_url),
                recent_commits: recent_commits.to_vec(),
            })
        }
        Err((status_code, err)) => {
            if let Some(dir) = workspace_dir
                && let Some((status, behind_by, ahead_by)) =
                    local_git_compare_counts(dir, reference_sha, &latest.sha)
            {
                return Ok(CommitCheck {
                    latest,
                    status,
                    behind_by: Some(behind_by),
                    ahead_by: Some(ahead_by),
                    compare_url: (behind_by > 0 || ahead_by > 0).then(|| {
                        format!(
                            "https://github.com/{owner}/{name}/compare/{reference_sha}...{branch}"
                        )
                    }),
                    recent_commits: recent_commits.to_vec(),
                });
            }
            if status_code == Some(StatusCode::NOT_FOUND) {
                Ok(CommitCheck {
                    latest,
                    status: CommitComparisonStatus::Unknown,
                    behind_by: None,
                    ahead_by: None,
                    compare_url: None,
                    recent_commits: recent_commits.to_vec(),
                })
            } else {
                Err(err)
            }
        }
    }
}

fn local_git_compare_counts(
    dir: &Path,
    reference_sha: &str,
    target_sha: &str,
) -> Option<(CommitComparisonStatus, u32, u32)> {
    let counts = run_git(
        dir,
        &[
            "rev-list",
            "--left-right",
            "--count",
            &format!("{reference_sha}...{target_sha}"),
        ],
    )
    .ok()?;
    let mut parts = counts.split_whitespace();
    let ahead = parts.next()?.parse::<u32>().ok()?;
    let behind = parts.next()?.parse::<u32>().ok()?;
    let status = match (ahead, behind) {
        (0, 0) => CommitComparisonStatus::UpToDate,
        (0, b) if b > 0 => CommitComparisonStatus::Behind,
        (a, 0) if a > 0 => CommitComparisonStatus::Ahead,
        _ => CommitComparisonStatus::Diverged,
    };
    Some((status, behind, ahead))
}

fn current_cef_version() -> Option<&'static str> {
    let v = env!("KOHARU_CEF_VERSION").trim();
    (!v.is_empty()).then_some(v)
}

fn extract_commit_from_release_body(body: Option<&str>) -> Option<String> {
    let text = body?;
    for line in text.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        let rest = if let Some(r) = lower.strip_prefix("commit:") {
            Some(&trimmed[trimmed.len() - r.len()..])
        } else if let Some(idx) = lower.find("<!-- commit:") {
            let after = &trimmed[idx + "<!-- commit:".len()..];
            Some(after.split("-->").next().unwrap_or(after))
        } else {
            None
        };
        if let Some(candidate) = rest {
            let sha = candidate.trim().trim_matches('`').split_whitespace().next().unwrap_or("");
            if is_commit_sha(sha) {
                return Some(sha.to_owned());
            }
        }
    }
    None
}

fn effective_release_commit(release: &GitHubRelease) -> Option<String> {
    if let Some(target) = release.target_commitish.as_deref()
        && is_commit_sha(target)
    {
        return Some(target.to_owned());
    }
    extract_commit_from_release_body(release.body.as_deref())
}

#[allow(clippy::too_many_arguments)]
fn build_release_entry(
    repo: RepoKind,
    release: GitHubRelease,
    build: &BuildInfo,
    current_semver: Option<&Version>,
    commit_check: Option<&CommitCheck>,
    has_pubkey: bool,
    os: &str,
    arch: &str,
    bundle: Option<BundleKind>,
) -> ReleaseEntry {
    let parsed_version = parse_release_version(&release.tag_name);
    let is_newer_semver = match (&parsed_version, current_semver) {
        (Some(remote), Some(current)) => remote > current,
        _ => false,
    };

    let release_commit = effective_release_commit(&release);
    let target_matches_commit = build.commit.as_deref().is_some_and(|commit| {
        release_commit
            .as_deref()
            .is_some_and(|target| sha_matches(commit, target))
    });
    let target_matches_upstream_base = build.upstream_base_commit.as_deref().is_some_and(|base| {
        release_commit
            .as_deref()
            .is_some_and(|target| sha_matches(base, target))
    });
    let version_matches = parsed_version
        .as_ref()
        .is_some_and(|ver| current_semver == Some(ver));

    let is_current = match repo {
        RepoKind::Fork => {
            target_matches_commit
                || (version_matches
                    && commit_check.is_some_and(|c| c.status == CommitComparisonStatus::UpToDate))
        }
        RepoKind::Upstream => target_matches_upstream_base || version_matches,
    };

    let is_newer_fork_release = repo == RepoKind::Fork
        && !is_current
        && (is_newer_semver
            || (commit_check.is_some_and(|c| c.status == CommitComparisonStatus::Behind)
                && is_release_newer_than_build(
                    &release,
                    release_commit.as_deref(),
                    build,
                    commit_check,
                )));
    let is_update_candidate = match repo {
        RepoKind::Fork => is_newer_fork_release,
        RepoKind::Upstream => !is_current && is_newer_semver,
    };

    let manifest_url = release
        .assets
        .iter()
        .find(|asset| asset.name == "latest.json")
        .map(|asset| asset.browser_download_url.clone());

    let installed_cef = if build.can_install_in_app {
        current_cef_version()
    } else {
        None
    };
    let asset =
        select_release_asset_with_cef(&release.assets, os, arch, bundle, installed_cef)
            .map(|(a, _)| a);
    let install_method = if !build.can_install_in_app {
        None
    } else if manifest_url.is_some() && has_pubkey {
        Some(InstallMethod::TauriUpdater)
    } else if asset.is_some() {
        Some(InstallMethod::DirectAsset)
    } else {
        None
    };

    ReleaseEntry {
        repo,
        tag_name: release.tag_name.clone(),
        name: release
            .name
            .as_deref()
            .and_then(non_empty)
            .unwrap_or(release.tag_name),
        version: parsed_version.map(|v| v.to_string()),
        target_commitish: release_commit.or(release.target_commitish),
        body: release.body.as_deref().and_then(non_empty),
        prerelease: release.prerelease,
        published_at: release.published_at,
        html_url: release.html_url,
        is_newer_semver,
        is_current,
        is_update_candidate,
        manifest_url,
        asset,
        install_method,
    }
}

fn is_release_newer_than_build(
    release: &GitHubRelease,
    release_commit: Option<&str>,
    build: &BuildInfo,
    commit_check: Option<&CommitCheck>,
) -> bool {
    if let (Some(target), Some(build_commit), Some(check)) = (
        release_commit.filter(|s| is_commit_sha(s)),
        build.commit.as_deref(),
        commit_check,
    ) {
        let target_idx = check
            .recent_commits
            .iter()
            .position(|c| sha_matches(&c.sha, target));
        let build_idx = check
            .recent_commits
            .iter()
            .position(|c| sha_matches(&c.sha, build_commit));
        if let (Some(t), Some(b)) = (target_idx, build_idx) {
            return t < b;
        }
    }
    match (
        release
            .published_at
            .as_deref()
            .and_then(parse_rfc3339_utc_secs),
        build
            .commit_date
            .as_deref()
            .and_then(parse_rfc3339_utc_secs),
    ) {
        (Some(published), Some(commit_date)) => published > commit_date,
        _ => false,
    }
}

async fn fetch_single_release<R: Runtime>(
    handle: &AppHandle<R>,
    repo: RepoKind,
    tag_name: &str,
    build: &BuildInfo,
) -> Result<CachedRelease> {
    let client = github_client()?;
    let (owner, name, _) = repo.owner_repo();
    let url = format!("https://api.github.com/repos/{owner}/{name}/releases/tags/{tag_name}");
    let release = github_get_json::<GitHubRelease>(&client, &url)
        .await
        .map_err(|(_, err)| err)?;
    let manifest_url = release
        .assets
        .iter()
        .find(|asset| asset.name == "latest.json")
        .map(|asset| asset.browser_download_url.clone());
    let has_pubkey = match repo {
        RepoKind::Fork => fork_updater_pubkey(handle).is_some(),
        RepoKind::Upstream => true,
    };
    let bundle = detect_bundle_kind();
    let installed_cef = if build.can_install_in_app {
        current_cef_version()
    } else {
        None
    };
    let asset = select_release_asset_with_cef(
        &release.assets,
        std::env::consts::OS,
        std::env::consts::ARCH,
        bundle,
        installed_cef,
    );
    let standalone_asset = select_release_asset_with_cef(
        &release.assets,
        std::env::consts::OS,
        std::env::consts::ARCH,
        bundle,
        None,
    );
    let install_method = if !build.can_install_in_app {
        None
    } else if manifest_url.is_some() && has_pubkey {
        Some(InstallMethod::TauriUpdater)
    } else if asset.is_some() {
        Some(InstallMethod::DirectAsset)
    } else {
        None
    };
    Ok(CachedRelease {
        manifest_url,
        asset,
        standalone_asset,
        install_method,
    })
}

async fn install_via_tauri_updater<R: Runtime>(
    handle: &AppHandle<R>,
    manifest_url: &str,
    pubkey: &str,
    on_event: &Channel<UpdateDownloadEvent>,
) -> Result<bool> {
    let url = Url::parse(manifest_url)?;
    let updater = handle
        .updater_builder()
        .endpoints(vec![url])?
        .pubkey(pubkey)
        .version_comparator(|_, _| true)
        .build()?;
    let Some(update) = updater.check().await? else {
        return Ok(false);
    };

    let mut started = false;
    let on_chunk_channel = on_event.clone();
    let on_finish_channel = on_event.clone();
    update
        .download_and_install(
            move |chunk_length, content_length| {
                if !started {
                    started = true;
                    let _ = on_chunk_channel.send(UpdateDownloadEvent::Started { content_length });
                }
                let _ = on_chunk_channel.send(UpdateDownloadEvent::Progress { chunk_length });
            },
            move || {
                let _ = on_finish_channel.send(UpdateDownloadEvent::Installing);
            },
        )
        .await?;
    let _ = on_event.send(UpdateDownloadEvent::Finished);
    Ok(true)
}

fn is_missing_target_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<tauri_plugin_updater::Error>(),
            Some(
                tauri_plugin_updater::Error::TargetNotFound(_)
                    | tauri_plugin_updater::Error::TargetsNotFound(_)
            )
        )
    })
}

#[derive(Serialize, Deserialize)]
struct CachedAssetMeta {
    url: String,
    size: u64,
    digest: Option<String>,
}

fn update_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("koharu")
        .join("updates")
}

fn sanitize_cache_segment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn cached_asset_paths(repo: RepoKind, tag_name: &str, asset: &ReleaseAsset) -> (String, PathBuf, PathBuf) {
    let repo_str = match repo {
        RepoKind::Fork => "fork",
        RepoKind::Upstream => "upstream",
    };
    let key = format!(
        "{repo_str}-{}-{}",
        sanitize_cache_segment(tag_name),
        sanitize_cache_segment(&asset.name)
    );
    let dir = update_cache_dir();
    let file_path = dir.join(&key);
    let meta_path = dir.join(format!("{key}.meta.json"));
    (key, file_path, meta_path)
}

fn is_valid_cached_asset(file_path: &Path, meta_path: &Path, asset: &ReleaseAsset) -> bool {
    let Ok(meta_bytes) = std::fs::read(meta_path) else {
        return false;
    };
    let Ok(meta) = serde_json::from_slice::<CachedAssetMeta>(&meta_bytes) else {
        return false;
    };
    if meta.url != asset.download_url || meta.digest != asset.digest {
        return false;
    }
    let Ok(fs_meta) = std::fs::metadata(file_path) else {
        return false;
    };
    if fs_meta.len() == 0 {
        return false;
    }
    if asset.size > 0 && fs_meta.len() != asset.size {
        return false;
    }
    meta.size == fs_meta.len()
}

fn prune_update_cache(dir: &Path, keep_path: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(PathBuf, SystemTime)> = entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p != keep_path
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".meta.json") || n.starts_with("koharu_update_"))
        })
        .map(|p| {
            let mtime = p
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            (p, mtime)
        })
        .collect();
    files.sort_by(|a, b| b.1.cmp(&a.1));
    for (old_path, _) in files.into_iter().skip(MAX_CACHED_UPDATES.saturating_sub(1)) {
        let _ = std::fs::remove_file(&old_path);
        if let Some(name) = old_path.file_name().and_then(|n| n.to_str()) {
            let _ = std::fs::remove_file(dir.join(format!("{name}.meta.json")));
        }
    }
}

fn write_all_at_file(file: &std::fs::File, mut offset: u64, mut buf: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt as _;
        while !buf.is_empty() {
            let written = file.write_at(buf, offset)?;
            if written == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "failed to write chunk at offset",
                ));
            }
            offset += written as u64;
            buf = &buf[written..];
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt as _;
        while !buf.is_empty() {
            let written = file.seek_write(buf, offset)?;
            if written == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "failed to write chunk at offset",
                ));
            }
            offset += written as u64;
            buf = &buf[written..];
        }
        Ok(())
    }
}

fn sha256_file(path: &Path) -> Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::with_capacity(512 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().to_vec())
}

async fn download_asset_cached(
    inflight: &Arc<Mutex<HashMap<String, Arc<InFlightDownload>>>>,
    repo: RepoKind,
    tag_name: &str,
    asset: &ReleaseAsset,
    on_event: Option<&Channel<UpdateDownloadEvent>>,
) -> Result<PathBuf> {
    let (key, cached_path, meta_path) = cached_asset_paths(repo, tag_name, asset);
    if is_valid_cached_asset(&cached_path, &meta_path, asset) {
        let size = std::fs::metadata(&cached_path)
            .map(|m| m.len())
            .unwrap_or(asset.size);
        if let Some(ch) = on_event {
            let _ = ch.send(UpdateDownloadEvent::Started {
                content_length: Some(size),
            });
            let _ = ch.send(UpdateDownloadEvent::Progress {
                chunk_length: usize::try_from(size).unwrap_or(usize::MAX),
            });
        }
        return Ok(cached_path);
    }

    // Check if another task (e.g., silent background prefetch) is already
    // downloading this exact asset; if so, join it and forward progress.
    let existing = {
        let mut map = inflight.lock().await;
        if let Some(active) = map.get(&key) {
            Some(Arc::clone(active))
        } else {
            let handle = Arc::new(InFlightDownload::default());
            map.insert(key.clone(), handle);
            None
        }
    };

    if let Some(active) = existing {
        let mut reported = 0u64;
        let mut started = false;
        loop {
            let notified = active.done.notified();
            let cur = active.downloaded.load(Ordering::Relaxed);
            let total = active.total.load(Ordering::Relaxed);
            if let Some(ch) = on_event {
                if !started && (total > 0 || cur > 0) {
                    started = true;
                    let _ = ch.send(UpdateDownloadEvent::Started {
                        content_length: (total > 0).then_some(total).or(Some(asset.size)),
                    });
                }
                if cur > reported {
                    let delta = cur - reported;
                    reported = cur;
                    let _ = ch.send(UpdateDownloadEvent::Progress {
                        chunk_length: usize::try_from(delta).unwrap_or(usize::MAX),
                    });
                }
            }
            if active.completed.load(Ordering::Acquire) {
                break;
            }
            tokio::select! {
                _ = notified => break,
                _ = tokio::time::sleep(Duration::from_millis(120)) => {}
            }
        }
        if is_valid_cached_asset(&cached_path, &meta_path, asset) {
            return Ok(cached_path);
        }
        // Background prefetch failed; take over cleanly below.
        let mut map = inflight.lock().await;
        map.insert(key.clone(), Arc::new(InFlightDownload::default()));
    }

    let tracker = {
        let map = inflight.lock().await;
        map.get(&key).cloned().unwrap_or_default()
    };

    let result = download_and_persist_asset(asset, &cached_path, &meta_path, on_event, &tracker).await;

    tracker.completed.store(true, Ordering::Release);
    tracker.done.notify_waiters();
    inflight.lock().await.remove(&key);
    result
}

async fn download_and_persist_asset(
    asset: &ReleaseAsset,
    cached_path: &Path,
    meta_path: &Path,
    on_event: Option<&Channel<UpdateDownloadEvent>>,
    tracker: &Arc<InFlightDownload>,
) -> Result<PathBuf> {
    let cache_dir = cached_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(update_cache_dir);
    std::fs::create_dir_all(&cache_dir)?;

    let (tmp, total_bytes) = download_asset_to_temp_in(&cache_dir, asset, on_event, tracker).await?;

    let persist_path = cached_path.to_path_buf();
    tmp.persist(&persist_path).map_err(|err| {
        anyhow!(
            "failed to store downloaded update at {}: {}",
            persist_path.display(),
            err.error
        )
    })?;
    let meta = CachedAssetMeta {
        url: asset.download_url.clone(),
        size: total_bytes,
        digest: asset.digest.clone(),
    };
    if let Ok(json) = serde_json::to_vec(&meta) {
        let _ = std::fs::write(meta_path, json);
    }
    prune_update_cache(&cache_dir, &persist_path);
    Ok(persist_path)
}

async fn download_asset_to_temp_in(
    dir: &Path,
    asset: &ReleaseAsset,
    on_event: Option<&Channel<UpdateDownloadEvent>>,
    tracker: &Arc<InFlightDownload>,
) -> Result<(tempfile::NamedTempFile, u64)> {
    let client = download_client()?;

    // Probe HEAD once to resolve GitHub CDN redirects and check Range support
    // so parallel workers hit the final CDN endpoint directly.
    if let Ok(head) = client
        .head(&asset.download_url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        && head.status().is_success()
    {
        let final_url = head.url().clone();
        let accepts_ranges = head
            .headers()
            .get(reqwest::header::ACCEPT_RANGES)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.to_ascii_lowercase().contains("bytes"));
        let head_len = head
            .headers()
            .get(reqwest::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0);
        if accepts_ranges
            && let Some(total) = head_len
            && total >= PARALLEL_DOWNLOAD_MIN_BYTES
        {
            match download_parallel_to_temp(&client, dir, &final_url, total, asset, on_event, tracker).await {
                Ok(tmp) => return Ok((tmp, total)),
                Err(err) => {
                    tracing::warn!(
                        "Parallel update download fell back to single stream for {}: {err:#}",
                        asset.name
                    );
                    tracker.downloaded.store(0, Ordering::Relaxed);
                }
            }
        }
    }

    download_single_stream_to_temp(&client, dir, asset, on_event, tracker).await
}

async fn download_parallel_to_temp(
    client: &reqwest::Client,
    dir: &Path,
    final_url: &Url,
    total: u64,
    asset: &ReleaseAsset,
    on_event: Option<&Channel<UpdateDownloadEvent>>,
    tracker: &Arc<InFlightDownload>,
) -> Result<tempfile::NamedTempFile> {
    tracker.total.store(total, Ordering::Relaxed);
    tracker.downloaded.store(0, Ordering::Relaxed);
    if let Some(ch) = on_event {
        let _ = ch.send(UpdateDownloadEvent::Started {
            content_length: Some(total),
        });
    }

    let tmp = tempfile::Builder::new()
        .prefix("koharu_update_")
        .tempfile_in(dir)
        .context("failed to create temporary file for update download")?;
    tmp.as_file()
        .set_len(total)
        .context("failed to preallocate temporary update file")?;
    let shared_file = Arc::new(
        tmp.as_file()
            .try_clone()
            .context("failed to clone temp file handle")?,
    );

    let worker_count = PARALLEL_DOWNLOAD_CONCURRENCY
        .min((total / (2 * 1024 * 1024)).max(2) as usize)
        .max(2);
    let chunk_size = total / worker_count as u64;
    let mut handles = Vec::with_capacity(worker_count);

    for idx in 0..worker_count {
        let start = idx as u64 * chunk_size;
        let end = if idx + 1 == worker_count {
            total - 1
        } else {
            (idx as u64 + 1) * chunk_size - 1
        };
        let expected_len = end - start + 1;
        let client = client.clone();
        let url = final_url.clone();
        let file = Arc::clone(&shared_file);
        let event_ch = on_event.cloned();
        let tracker_clone = Arc::clone(tracker);
        let asset_name = asset.name.clone();

        handles.push(tokio::spawn(async move {
            let response = client
                .get(url)
                .header(reqwest::header::RANGE, format!("bytes={start}-{end}"))
                .send()
                .await
                .with_context(|| format!("failed to fetch chunk {idx} of {asset_name}"))?;
            ensure!(
                response.status() == StatusCode::PARTIAL_CONTENT,
                "server returned {} instead of 206 Partial Content for chunk {idx}",
                response.status()
            );

            let mut offset = start;
            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk
                    .with_context(|| format!("failed reading chunk {idx} of {asset_name}"))?;
                let len = chunk.len() as u64;
                ensure!(
                    offset + len <= end + 1,
                    "chunk {idx} overflowed expected range"
                );
                let file_ref = Arc::clone(&file);
                let write_offset = offset;
                let data = chunk;
                tokio::task::spawn_blocking(move || write_all_at_file(&file_ref, write_offset, &data))
                    .await??;
                offset += len;
                tracker_clone.downloaded.fetch_add(len, Ordering::Relaxed);
                if let Some(ch) = event_ch.as_ref() {
                    let _ = ch.send(UpdateDownloadEvent::Progress {
                        chunk_length: len as usize,
                    });
                }
            }
            ensure!(
                offset - start == expected_len,
                "chunk {idx} truncated (received {} of {expected_len} bytes)",
                offset - start
            );
            Ok::<(), anyhow::Error>(())
        }));
    }

    for result in futures::future::join_all(handles).await {
        result??;
    }

    if let Some(expected_digest) = asset.digest.as_deref() {
        let path = tmp.path().to_path_buf();
        let actual = tokio::task::spawn_blocking(move || sha256_file(&path)).await??;
        verify_sha256(expected_digest, &actual)?;
    }

    Ok(tmp)
}

async fn download_single_stream_to_temp(
    client: &reqwest::Client,
    dir: &Path,
    asset: &ReleaseAsset,
    on_event: Option<&Channel<UpdateDownloadEvent>>,
    tracker: &Arc<InFlightDownload>,
) -> Result<(tempfile::NamedTempFile, u64)> {
    let response = client
        .get(&asset.download_url)
        .send()
        .await
        .with_context(|| format!("failed to download {}", asset.name))?
        .error_for_status()
        .with_context(|| format!("download returned an error for {}", asset.name))?;

    let content_length = response
        .content_length()
        .or_else(|| (asset.size > 0).then_some(asset.size));
    tracker
        .total
        .store(content_length.unwrap_or(0), Ordering::Relaxed);
    tracker.downloaded.store(0, Ordering::Relaxed);
    if let Some(ch) = on_event {
        let _ = ch.send(UpdateDownloadEvent::Started { content_length });
    }

    let mut tmp = tempfile::Builder::new()
        .prefix("koharu_update_")
        .tempfile_in(dir)
        .context("failed to create temporary file for update download")?;
    let mut hasher = Sha256::new();
    let mut total_written = 0u64;
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("failed while downloading {}", asset.name))?;
        hasher.update(&chunk);
        tmp.write_all(&chunk)
            .with_context(|| format!("failed writing downloaded chunk for {}", asset.name))?;
        total_written += chunk.len() as u64;
        tracker
            .downloaded
            .fetch_add(chunk.len() as u64, Ordering::Relaxed);
        if let Some(ch) = on_event {
            let _ = ch.send(UpdateDownloadEvent::Progress {
                chunk_length: chunk.len(),
            });
        }
    }
    tmp.flush()?;

    if let Some(expected_digest) = asset.digest.as_deref() {
        verify_sha256(expected_digest, &hasher.finalize())?;
    }
    Ok((tmp, total_written))
}

async fn install_direct_asset<R: Runtime>(
    handle: &AppHandle<R>,
    inflight: &Arc<Mutex<HashMap<String, Arc<InFlightDownload>>>>,
    repo: RepoKind,
    asset: &ReleaseAsset,
    format: AssetFormat,
    tag_name: &str,
    on_event: &Channel<UpdateDownloadEvent>,
) -> Result<bool> {
    let cached_path =
        download_asset_cached(inflight, repo, tag_name, asset, Some(on_event)).await?;
    let _ = on_event.send(UpdateDownloadEvent::Installing);
    let handle_clone = handle.clone();
    let tag = tag_name.to_owned();
    let needs_relaunch = tokio::task::spawn_blocking(move || {
        install_platform_file(&handle_clone, format, &cached_path, &tag)
    })
    .await??;

    let _ = on_event.send(UpdateDownloadEvent::Finished);
    Ok(needs_relaunch)
}

fn verify_sha256(expected_digest: &str, actual: &[u8]) -> Result<()> {
    let expected = expected_digest
        .strip_prefix("sha256:")
        .unwrap_or(expected_digest)
        .trim()
        .to_ascii_lowercase();
    let actual_hex = actual
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    ensure!(
        actual_hex == expected,
        "downloaded file checksum mismatch (expected {expected}, got {actual_hex})"
    );
    Ok(())
}

fn select_latest_release(releases: &[ReleaseEntry]) -> Option<ReleaseEntry> {
    let pick_highest = |prerelease: bool| {
        releases
            .iter()
            .enumerate()
            .filter(|(_, release)| release.prerelease == prerelease)
            .max_by(|(left_idx, left), (right_idx, right)| {
                let left_ver = left.version.as_deref().and_then(parse_release_version);
                let right_ver = right.version.as_deref().and_then(parse_release_version);
                left_ver
                    .cmp(&right_ver)
                    .then_with(|| right_idx.cmp(left_idx))
            })
            .map(|(_, release)| release.clone())
    };
    let stable = pick_highest(false);
    // For the fork, if the highest stable release is already installed (not an
    // update candidate) and a newer rolling nightly/pre-release IS a candidate,
    // surface the pre-release so one-click updates pick up nightly CI builds.
    if let Some(ref stable_rel) = stable
        && stable_rel.repo == RepoKind::Fork
        && !stable_rel.is_update_candidate
        && let Some(pre) = releases
            .iter()
            .filter(|r| r.prerelease && r.is_update_candidate)
            .max_by_key(|r| {
                r.published_at
                    .as_deref()
                    .and_then(parse_rfc3339_utc_secs)
                    .unwrap_or(0)
            })
    {
        return Some(pre.clone());
    }
    stable.or_else(|| pick_highest(true))
}

fn parse_release_version(tag: &str) -> Option<Version> {
    let trimmed = tag.trim().trim_start_matches(['v', 'V']);
    Version::parse(trimmed).ok()
}

fn is_commit_sha(value: &str) -> bool {
    let len = value.len();
    (7..=40).contains(&len) && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn sha_matches(left: &str, right: &str) -> bool {
    let left = left.trim();
    let right = right.trim();
    !left.is_empty()
        && !right.is_empty()
        && (left.eq_ignore_ascii_case(right)
            || (left.len() >= 7
                && right.len() >= 7
                && (left
                    .to_ascii_lowercase()
                    .starts_with(&right.to_ascii_lowercase())
                    || right
                        .to_ascii_lowercase()
                        .starts_with(&left.to_ascii_lowercase()))))
}

fn classify_asset(name: &str, os: &str) -> Option<AssetFormat> {
    let lower = name.to_ascii_lowercase();
    if [
        ".sig",
        ".sha256",
        ".sha512",
        ".asc",
        ".txt",
        ".json",
        ".blockmap",
        ".yml",
        ".yaml",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
    {
        return None;
    }

    match os {
        "macos" => {
            if lower.ends_with(".app-delta.tar.gz") {
                Some(AssetFormat::MacAppDeltaTarGz)
            } else if lower.ends_with(".app.tar.gz") || lower.ends_with(".tar.gz") {
                Some(AssetFormat::MacAppTarGz)
            } else if lower.ends_with(".dmg") {
                Some(AssetFormat::MacDmg)
            } else if lower.ends_with(".zip") {
                Some(AssetFormat::MacZip)
            } else {
                None
            }
        }
        "windows" => {
            if lower.ends_with(".msi") {
                Some(AssetFormat::WindowsMsi)
            } else if lower.ends_with(".exe") {
                Some(AssetFormat::WindowsNsis)
            } else if lower.ends_with(".zip") {
                Some(AssetFormat::WindowsZip)
            } else {
                None
            }
        }
        "linux" => {
            if lower.ends_with(".appimage.tar.gz") {
                Some(AssetFormat::LinuxAppImageTarGz)
            } else if lower.ends_with(".appimage") {
                Some(AssetFormat::LinuxAppImage)
            } else if lower.ends_with(".deb") {
                Some(AssetFormat::LinuxDeb)
            } else if lower.ends_with(".rpm") {
                Some(AssetFormat::LinuxRpm)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn matches_arch(name_lower: &str, arch: &str) -> Option<i32> {
    let has_arm64 = name_lower.contains("aarch64") || name_lower.contains("arm64");
    let has_x64 = name_lower.contains("x86_64")
        || name_lower.contains("amd64")
        || name_lower.contains("x64")
        || name_lower.contains("win64");
    let has_universal = name_lower.contains("universal");
    let has_32bit = name_lower.contains("i686")
        || name_lower.contains("armv7")
        || name_lower.contains("win32")
        || (name_lower.contains("x86") && !name_lower.contains("x86_64"));

    match arch {
        "aarch64" => {
            if has_arm64 {
                Some(20)
            } else if has_universal {
                Some(10)
            } else if has_x64 || has_32bit {
                None
            } else {
                Some(0)
            }
        }
        "x86_64" => {
            if has_x64 {
                Some(20)
            } else if has_universal {
                Some(10)
            } else if has_arm64 || has_32bit {
                None
            } else {
                Some(0)
            }
        }
        _ => Some(0),
    }
}

/// Extracts the required CEF version from a macOS delta archive name such as
/// `Better_Koharu_GCP_cef156.6.1_aarch64.app-delta.tar.gz`.
fn extract_delta_cef_version(name_lower: &str) -> Option<&str> {
    for prefix in ["_cef", "-cef"] {
        if let Some(idx) = name_lower.find(prefix) {
            let rest = &name_lower[idx + prefix.len()..];
            let end = rest.find(['_', '-']).unwrap_or(rest.len());
            let ver = &rest[..end];
            if !ver.is_empty() && ver.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                return Some(ver);
            }
        }
    }
    None
}

#[cfg(test)]
fn select_release_asset(
    assets: &[GitHubAsset],
    os: &str,
    arch: &str,
    bundle: Option<BundleKind>,
) -> Option<(ReleaseAsset, AssetFormat)> {
    select_release_asset_with_cef(assets, os, arch, bundle, None)
}

fn select_release_asset_with_cef(
    assets: &[GitHubAsset],
    os: &str,
    arch: &str,
    bundle: Option<BundleKind>,
    installed_cef_version: Option<&str>,
) -> Option<(ReleaseAsset, AssetFormat)> {
    let mut best: Option<(i32, usize, ReleaseAsset, AssetFormat)> = None;

    for (index, asset) in assets.iter().enumerate() {
        let lower = asset.name.to_ascii_lowercase();
        let Some(format) = classify_asset(&asset.name, os) else {
            continue;
        };
        let Some(arch_bonus) = matches_arch(&lower, arch) else {
            continue;
        };

        let base_score = match (os, format, bundle) {
            ("macos", AssetFormat::MacAppDeltaTarGz, Some(BundleKind::App)) => {
                let Some(installed_cef) = installed_cef_version else {
                    continue;
                };
                let Some(asset_cef) = extract_delta_cef_version(&lower) else {
                    continue;
                };
                if asset_cef.eq_ignore_ascii_case(installed_cef) {
                    120
                } else {
                    continue;
                }
            }
            ("macos", AssetFormat::MacAppDeltaTarGz, _) => continue,
            ("macos", AssetFormat::MacAppTarGz, _) => {
                if lower.ends_with(".app.tar.gz") {
                    100
                } else {
                    85
                }
            }
            ("macos", AssetFormat::MacDmg, _) => 80,
            ("macos", AssetFormat::MacZip, _) => {
                if lower.contains("mac") || lower.contains("darwin") || arch_bonus > 0 {
                    60
                } else {
                    continue;
                }
            }
            ("windows", AssetFormat::WindowsMsi, Some(BundleKind::Msi)) => 100,
            ("windows", AssetFormat::WindowsZip, Some(BundleKind::Msi)) => {
                if lower.contains("msi") { 90 } else { 60 }
            }
            ("windows", AssetFormat::WindowsNsis, Some(BundleKind::Msi)) => 70,
            ("windows", AssetFormat::WindowsNsis, _) => {
                if lower.contains("setup") {
                    100
                } else {
                    95
                }
            }
            ("windows", AssetFormat::WindowsZip, _) => {
                if lower.contains("nsis") || lower.contains("setup") {
                    90
                } else if lower.contains("msi") {
                    70
                } else {
                    continue;
                }
            }
            ("windows", AssetFormat::WindowsMsi, _) => 80,
            ("linux", AssetFormat::LinuxDeb, Some(BundleKind::Deb)) => 100,
            ("linux", AssetFormat::LinuxRpm, Some(BundleKind::Rpm)) => 100,
            ("linux", AssetFormat::LinuxAppImageTarGz, Some(BundleKind::AppImage) | None) => 100,
            ("linux", AssetFormat::LinuxAppImage, Some(BundleKind::AppImage) | None) => 90,
            ("linux", AssetFormat::LinuxDeb, None) => 70,
            ("linux", AssetFormat::LinuxRpm, None) => 60,
            ("linux", _, Some(_)) => continue,
            _ => continue,
        };

        let score = base_score + arch_bonus;
        let candidate = ReleaseAsset {
            name: asset.name.clone(),
            download_url: asset.browser_download_url.clone(),
            size: asset.size,
            digest: asset.digest.clone(),
        };
        if best
            .as_ref()
            .is_none_or(|(best_score, _, _, _)| score > *best_score)
        {
            best = Some((score, index, candidate, format));
        }
    }

    best.map(|(_, _, asset, format)| (asset, format))
}

fn install_platform_file<R: Runtime>(
    handle: &AppHandle<R>,
    format: AssetFormat,
    archive_path: &Path,
    tag_name: &str,
) -> Result<bool> {
    #[cfg(target_os = "macos")]
    {
        let _ = (handle, tag_name);
        install_macos(format, archive_path)?;
        Ok(true)
    }

    #[cfg(windows)]
    {
        let bytes = std::fs::read(archive_path)?;
        install_windows(handle, format, &bytes, tag_name)?;
        Ok(false)
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "dragonfly",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    ))]
    {
        let _ = (handle, tag_name);
        let bytes = std::fs::read(archive_path)?;
        install_linux(format, &bytes)?;
        Ok(true)
    }

    #[cfg(not(any(
        target_os = "macos",
        windows,
        target_os = "linux",
        target_os = "dragonfly",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    )))]
    {
        let _ = (handle, format, archive_path, tag_name);
        bail!("in-app installation is not supported on this operating system");
    }
}

#[cfg(target_os = "macos")]
fn install_macos(format: AssetFormat, archive_path: &Path) -> Result<()> {
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    let exe = std::env::current_exe()?;
    let app_bundle = exe
        .ancestors()
        .find(|ancestor| {
            ancestor
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
        })
        .context("cannot locate running .app bundle")?
        .to_path_buf();

    let app_dev = std::fs::symlink_metadata(&app_bundle)?.dev();
    let tmp_root = [
        Some(std::env::temp_dir()),
        app_bundle.parent().map(Path::to_path_buf),
    ]
    .into_iter()
    .flatten()
    .find(|dir| dir.metadata().is_ok_and(|meta| meta.dev() == app_dev))
    .context("no temporary directory exists on the same volume as the application")?;

    let tmp_backup_dir = tempfile::Builder::new()
        .prefix("koharu_current_app")
        .tempdir_in(&tmp_root)?;
    let tmp_extract_dir = tempfile::Builder::new()
        .prefix("koharu_updated_app")
        .tempdir_in(&tmp_root)?;

    match format {
        AssetFormat::MacAppDeltaTarGz => {
            install_macos_delta_tar_gz(archive_path, &app_bundle, tmp_extract_dir.path())?
        }
        AssetFormat::MacAppTarGz => {
            extract_macos_tar_gz_from_path(archive_path, tmp_extract_dir.path(), false)?
        }
        AssetFormat::MacDmg => extract_macos_dmg_from_path(archive_path, tmp_extract_dir.path())?,
        AssetFormat::MacZip => extract_macos_zip_from_path(archive_path, tmp_extract_dir.path())?,
        _ => bail!("unsupported macOS package format"),
    }

    ensure!(
        tmp_extract_dir.path().join("Contents").is_dir(),
        "extracted macOS update does not contain an app bundle"
    );

    // Re-sign the staged app bundle with the running app's stable local
    // signing identity (or any available local Code Signing cert) so macOS
    // Keychain keeps trusting "Always Allow" across updates instead of
    // reverting to an ad-hoc CDHash signature.
    resign_macos_bundle(
        &app_bundle,
        tmp_extract_dir.path(),
        matches!(format, AssetFormat::MacAppDeltaTarGz),
    );

    std::fs::set_permissions(
        tmp_extract_dir.path(),
        std::fs::Permissions::from_mode(0o755),
    )?;

    let backup = tmp_backup_dir.path().join("current_app");
    let moved = match macos_swap_bundle(&app_bundle, tmp_extract_dir.path()) {
        Err(err) if err.kind() != std::io::ErrorKind::PermissionDenied => {
            macos_replace_bundle(&app_bundle, tmp_extract_dir.path(), &backup)
        }
        other => other,
    };

    let need_authorization = match moved {
        Ok(()) => false,
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => true,
        Err(err) => {
            if let Some(kept) = macos_keep_backup_if_not_restored(
                &app_bundle,
                tmp_backup_dir,
                &backup,
                dirs::home_dir().as_deref(),
            ) {
                bail!(
                    "failed to install update; previous version saved at {}",
                    kept.display()
                );
            }
            return Err(err.into());
        }
    };

    if need_authorization {
        let script = format!(
            "do shell script {} with administrator privileges",
            applescript_string(&privileged_install_command(
                &app_bundle,
                tmp_extract_dir.path(),
                &backup,
            ))
        );
        let status = std::process::Command::new("osascript")
            .args(["-e", &script])
            .status()
            .context("failed to prompt for administrator privileges")?;
        if !status.success() {
            if let Some(kept) = macos_keep_backup_if_not_restored(
                &app_bundle,
                tmp_backup_dir,
                &backup,
                dirs::home_dir().as_deref(),
            ) {
                bail!(
                    "failed to move the updated app into place; previous version saved at {}",
                    kept.display()
                );
            }
            bail!("administrator authorization failed while installing update");
        }
    }

    let _ = std::process::Command::new("xattr")
        .args(["-dr", "com.apple.quarantine"])
        .arg(&app_bundle)
        .status();
    let _ = std::process::Command::new("touch")
        .arg(&app_bundle)
        .status();
    Ok(())
}

#[cfg(target_os = "macos")]
fn install_macos_delta_tar_gz(
    archive_path: &Path,
    running_app: &Path,
    dest: &Path,
) -> Result<()> {
    // APFS copy-on-write clone of the installed app's Contents/ (~10ms, zero
    // disk writes for the 325 MB Chromium Embedded Framework), falling back to
    // `ditto` on non-APFS volumes.
    let src_contents = running_app.join("Contents");
    let dst_contents = dest.join("Contents");
    let cloned = std::process::Command::new("cp")
        .arg("-cR")
        .arg(&src_contents)
        .arg(&dst_contents)
        .status()
        .is_ok_and(|s| s.success());
    if !cloned {
        let _ = std::fs::remove_dir_all(&dst_contents);
        let ditto = std::process::Command::new("ditto")
            .arg(running_app)
            .arg(dest)
            .status()
            .context("failed to clone current app bundle for delta update")?;
        ensure!(ditto.success(), "failed to stage current app bundle for delta update");
    }

    // Apply the delta overlay (Contents/MacOS/koharu, Contents/Info.plist, etc.),
    // replacing existing files cleanly so APFS CoW blocks of the running app are
    // untouched. Codesigning happens uniformly in `install_macos` right after
    // staging completes.
    extract_macos_tar_gz_from_path(archive_path, dest, true)?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn resign_macos_bundle(running_app: &Path, staged_app: &Path, is_delta: bool) {
    let running_authority = std::process::Command::new("codesign")
        .args(["-dvv"])
        .arg(running_app)
        .output()
        .ok()
        .and_then(|out| {
            let stderr = String::from_utf8_lossy(&out.stderr);
            parse_codesign_authority(&stderr)
        });
    let identities = std::process::Command::new("security")
        .args(["find-identity", "-v", "-p", "codesigning"])
        .output()
        .ok()
        .map(|out| parse_codesigning_identities(&String::from_utf8_lossy(&out.stdout)))
        .unwrap_or_default();

    let selected = select_macos_signing_identity(running_authority.as_deref(), &identities);
    if let Some((hash, label)) = selected {
        let same_authority = is_delta && running_authority.as_deref() == Some(label.as_str());
        if same_authority {
            let binary = staged_app.join("Contents").join("MacOS").join("koharu");
            let bin_ok = !binary.is_file()
                || std::process::Command::new("codesign")
                    .args(["--force", "--sign", &hash])
                    .arg(&binary)
                    .status()
                    .is_ok_and(|s| s.success());
            let app_ok = bin_ok
                && std::process::Command::new("codesign")
                    .args(["--force", "--sign", &hash])
                    .arg(staged_app)
                    .status()
                    .is_ok_and(|s| s.success());
            if app_ok {
                return;
            }
        }
        let deep_ok = std::process::Command::new("codesign")
            .args(["--force", "--deep", "--sign", &hash])
            .arg(staged_app)
            .status()
            .is_ok_and(|s| s.success());
        if deep_ok {
            return;
        }
        tracing::warn!(
            identity = %label,
            "failed to re-sign staged macOS update with local certificate; falling back"
        );
    }

    if is_delta {
        let binary = staged_app.join("Contents").join("MacOS").join("koharu");
        if binary.is_file() {
            let _ = std::process::Command::new("codesign")
                .args(["--force", "--sign", "-"])
                .arg(&binary)
                .status();
        }
        let _ = std::process::Command::new("codesign")
            .args(["--force", "--sign", "-"])
            .arg(staged_app)
            .status();
    }
}

fn parse_codesign_authority(codesign_stderr: &str) -> Option<String> {
    codesign_stderr
        .lines()
        .find_map(|line| line.strip_prefix("Authority="))
        .map(str::trim)
        .filter(|authority| !authority.is_empty())
        .map(str::to_owned)
}

fn parse_codesigning_identities(stdout: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some((_, rest)) = trimmed.split_once(')') else {
            continue;
        };
        let rest = rest.trim();
        let Some((hash, tail)) = rest.split_once(char::is_whitespace) else {
            continue;
        };
        if hash.len() != 40 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let tail = tail.trim();
        let Some(label) = tail.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
            continue;
        };
        if !label.is_empty() {
            out.push((hash.to_owned(), label.to_owned()));
        }
    }
    out
}

fn select_macos_signing_identity(
    running_authority: Option<&str>,
    identities: &[(String, String)],
) -> Option<(String, String)> {
    if let Some(authority) = running_authority
        && let Some(found) = identities.iter().find(|(_, label)| label == authority)
    {
        return Some(found.clone());
    }
    identities
        .iter()
        .min_by_key(|(_, label)| {
            if label.contains("Better Koharu") {
                0
            } else if label.contains("Developer ID Application:") {
                1
            } else if label.contains("Apple Development:") {
                2
            } else {
                3
            }
        })
        .cloned()
}

#[cfg(target_os = "macos")]
fn extract_macos_tar_gz_from_path(
    archive_path: &Path,
    dest: &Path,
    overlay_existing: bool,
) -> Result<()> {
    let file = std::fs::File::open(archive_path)
        .with_context(|| format!("failed to open {}", archive_path.display()))?;
    let reader = BufReader::with_capacity(1024 * 1024, file);
    let decoder = GzDecoder::new(reader);
    let mut archive = Archive::new(decoder);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let raw_path = entry.path()?.into_owned();
        let mut components = raw_path.components().peekable();
        if let Some(Component::Normal(first)) = components.peek()
            && first.to_string_lossy().ends_with(".app")
        {
            components.next();
        }
        let rel = safe_relative_path(components)?;
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out_path = dest.join(rel);
        if entry.header().entry_type().is_dir() {
            std::fs::create_dir_all(&out_path)?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if overlay_existing && out_path.symlink_metadata().is_ok() {
            let _ = std::fs::remove_file(&out_path);
        }
        entry.unpack(&out_path)?;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn extract_macos_dmg_from_path(dmg_path: &Path, dest: &Path) -> Result<()> {
    struct MountGuard(PathBuf);
    impl Drop for MountGuard {
        fn drop(&mut self) {
            let _ = std::process::Command::new("hdiutil")
                .args(["detach", "-force"])
                .arg(&self.0)
                .status();
        }
    }

    let tmp_dmg_dir = tempfile::tempdir()?;
    let mount_dir = tmp_dmg_dir.path().join("mount");
    std::fs::create_dir_all(&mount_dir)?;

    let status = std::process::Command::new("hdiutil")
        .args(["attach", "-nobrowse", "-readonly", "-mountpoint"])
        .arg(&mount_dir)
        .arg(dmg_path)
        .status()
        .context("failed to run hdiutil")?;
    ensure!(status.success(), "failed to mount update disk image");
    let _guard = MountGuard(mount_dir.clone());

    let app_entry = std::fs::read_dir(&mount_dir)?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.is_dir()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
        })
        .context("disk image does not contain an .app bundle")?;

    let copy_status = std::process::Command::new("ditto")
        .arg(&app_entry)
        .arg(dest)
        .status()
        .context("failed to copy updated app bundle")?;
    ensure!(
        copy_status.success(),
        "failed to copy updated app bundle from disk image"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn extract_macos_zip_from_path(zip_path: &Path, dest: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt as _;

    let file = std::fs::File::open(zip_path)
        .with_context(|| format!("failed to open {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)?;
    let mut app_prefix: Option<String> = None;
    for i in 0..archive.len() {
        let file = archive.by_index(i)?;
        if let Some(first) = file.name()?.split('/').next()
            && first.ends_with(".app")
        {
            app_prefix = Some(first.to_owned());
            break;
        }
    }

    for i in 0..archive.len() {
        let mut file = archive.by_index(i)?;
        let Some(raw) = file.enclosed_name() else {
            continue;
        };
        let mut components = raw.components().peekable();
        if let Some(prefix) = &app_prefix
            && let Some(Component::Normal(first)) = components.peek()
            && first.to_string_lossy() == prefix.as_str()
        {
            components.next();
        }
        let rel = safe_relative_path(components)?;
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out_path = dest.join(rel);
        if file.is_dir() {
            std::fs::create_dir_all(&out_path)?;
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = std::fs::File::create(&out_path)?;
            std::io::copy(&mut file, &mut out)?;
            if let Some(mode) = file.unix_mode() {
                std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(mode))?;
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn safe_relative_path<'a>(components: impl Iterator<Item = Component<'a>>) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for component in components {
        match component {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("invalid archive path")
            }
        }
    }
    Ok(out)
}

#[cfg(target_os = "macos")]
fn macos_swap_bundle(target: &Path, staged: &Path) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt as _;

    let from = CString::new(staged.as_os_str().as_bytes())?;
    let to = CString::new(target.as_os_str().as_bytes())?;
    // SAFETY: both pointers are valid NUL-terminated strings that outlive the call.
    let result = unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_SWAP) };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "macos")]
fn macos_replace_bundle(target: &Path, staged: &Path, backup: &Path) -> std::io::Result<()> {
    std::fs::rename(target, backup)?;
    if let Err(err) = std::fs::rename(staged, target) {
        let _ = std::fs::rename(backup, target);
        return Err(err);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn macos_keep_backup_if_not_restored(
    target: &Path,
    backup_dir: tempfile::TempDir,
    backup: &Path,
    fallback_dir: Option<&Path>,
) -> Option<PathBuf> {
    if std::fs::symlink_metadata(target).is_ok() || std::fs::symlink_metadata(backup).is_err() {
        return None;
    }
    let mut name = target.file_stem().unwrap_or_default().to_os_string();
    name.push(" (previous version)");
    if let Some(ext) = target.extension() {
        name.push(".");
        name.push(ext);
    }
    let kept = [target.parent(), fallback_dir]
        .into_iter()
        .flatten()
        .map(|dir| dir.join(&name))
        .filter(|candidate| std::fs::symlink_metadata(candidate).is_err())
        .find(|candidate| std::fs::rename(backup, candidate).is_ok());

    match kept {
        Some(kept) => Some(kept),
        None => {
            let _ = backup_dir.keep();
            Some(backup.to_path_buf())
        }
    }
}

#[cfg(target_os = "macos")]
const SWAP_BUNDLE_JXA: &str = r#"function run(argv) {
  ObjC.import("stdio");
  return $.renamex_np(argv[0], argv[1], 2) === 0 ? "swapped" : "failed";
}"#;

#[cfg(target_os = "macos")]
fn privileged_install_command(target: &Path, staged: &Path, backup: &Path) -> String {
    let swap = sh_quote(Path::new(SWAP_BUNDLE_JXA));
    let target = sh_quote(target);
    let staged = sh_quote(staged);
    let backup = sh_quote(backup);
    format!(
        "case \"$(/usr/bin/osascript -l JavaScript -e {swap} {staged} {target} 2>/dev/null)\" in swapped) rm -rf {staged};; failed) mv -f {target} {backup} && {{ mv -f {staged} {target} || {{ mv -f {backup} {target}; exit 1; }}; }} && rm -rf {backup};; *) exit 1;; esac"
    )
}

#[cfg(target_os = "macos")]
fn sh_quote(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', r"'\''"))
}

#[cfg(target_os = "macos")]
fn applescript_string(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', r"\\").replace('"', "\\\""))
}

#[cfg(windows)]
fn install_windows<R: Runtime>(
    handle: &AppHandle<R>,
    format: AssetFormat,
    bytes: &[u8],
    tag_name: &str,
) -> Result<()> {
    use std::ffi::OsStr;
    use std::os::windows::process::CommandExt as _;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let temp_dir = tempfile::Builder::new()
        .prefix(&format!("koharu-{tag_name}-updater-"))
        .tempdir()?
        .keep();

    let installer_path = match format {
        AssetFormat::WindowsZip => {
            let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))?;
            archive.extract(&temp_dir)?;
            std::fs::read_dir(&temp_dir)?
                .filter_map(std::result::Result::ok)
                .map(|e| e.path())
                .find(|p| matches!(p.extension().and_then(OsStr::to_str), Some("exe" | "msi")))
                .context("update archive does not contain an installer")?
        }
        AssetFormat::WindowsNsis => {
            ensure!(infer::app::is_exe(bytes), "invalid Windows .exe installer");
            let path = temp_dir.join(format!("koharu-{tag_name}-setup.exe"));
            std::fs::write(&path, bytes)?;
            path
        }
        AssetFormat::WindowsMsi => {
            ensure!(
                infer::archive::is_msi(bytes),
                "invalid Windows .msi installer"
            );
            let path = temp_dir.join(format!("koharu-{tag_name}.msi"));
            std::fs::write(&path, bytes)?;
            path
        }
        _ => bail!("unsupported Windows installer format"),
    };

    let is_msi = installer_path
        .extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("msi"));

    let (program, args) = if is_msi {
        let msiexec = std::env::var("SYSTEMROOT").map_or_else(
            |_| "msiexec.exe".to_owned(),
            |root| format!("{root}\\System32\\msiexec.exe"),
        );
        (
            msiexec,
            format!(
                "/i \"{}\" /passive /promptrestart AUTOLAUNCHAPP=True",
                installer_path.display()
            ),
        )
    } else {
        (
            installer_path.to_string_lossy().into_owned(),
            "/P /UPDATE /R".to_owned(),
        )
    };

    handle.cleanup_before_exit();
    let status = std::process::Command::new("powershell")
        .creation_flags(CREATE_NO_WINDOW)
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-Command",
            "Start-Process -FilePath $env:KOHARU_UPDATER_FILE -ArgumentList $env:KOHARU_UPDATER_ARGS",
        ])
        .env("KOHARU_UPDATER_FILE", &program)
        .env("KOHARU_UPDATER_ARGS", &args)
        .status()
        .context("failed to launch Windows installer")?;
    ensure!(
        status.success(),
        "Windows installer launch was cancelled or failed"
    );
    std::process::exit(0);
}

#[cfg(any(
    target_os = "linux",
    target_os = "dragonfly",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd"
))]
fn install_linux(format: AssetFormat, bytes: &[u8]) -> Result<()> {
    match format {
        AssetFormat::LinuxAppImage | AssetFormat::LinuxAppImageTarGz => {
            use std::ffi::OsStr;
            use std::os::unix::fs::MetadataExt as _;

            let appimage_path = std::env::var_os("APPIMAGE")
                .map(PathBuf::from)
                .context("APPIMAGE path is not set")?;
            let app_dev = appimage_path.metadata()?.dev();
            let tmp_root = [
                Some(std::env::temp_dir()),
                dirs::cache_dir(),
                appimage_path.parent().map(Path::to_path_buf),
            ]
            .into_iter()
            .flatten()
            .find(|dir| dir.metadata().is_ok_and(|meta| meta.dev() == app_dev))
            .context("no temporary directory exists on the same mount point as the AppImage")?;

            let tmp_dir = tempfile::Builder::new()
                .prefix("koharu_current_app")
                .tempdir_in(tmp_root)?;
            let backup = tmp_dir.path().join("current_app.AppImage");
            let permissions = std::fs::metadata(&appimage_path)?.permissions();

            if format == AssetFormat::LinuxAppImage {
                ensure!(infer::app::is_elf(bytes), "invalid AppImage binary");
                std::fs::rename(&appimage_path, &backup)?;
                if let Err(err) = std::fs::write(&appimage_path, bytes)
                    .and_then(|_| std::fs::set_permissions(&appimage_path, permissions))
                {
                    let _ = std::fs::rename(&backup, &appimage_path);
                    return Err(err.into());
                }
                return Ok(());
            }

            std::fs::rename(&appimage_path, &backup)?;
            let decoder = GzDecoder::new(std::io::Cursor::new(bytes));
            let mut archive = Archive::new(decoder);
            for mut entry in archive.entries()?.flatten() {
                if let Ok(path) = entry.path()
                    && path.extension() == Some(OsStr::new("AppImage"))
                {
                    if let Err(err) = entry
                        .unpack(&appimage_path)
                        .and_then(|_| std::fs::set_permissions(&appimage_path, permissions))
                    {
                        let _ = std::fs::rename(&backup, &appimage_path);
                        return Err(err.into());
                    }
                    return Ok(());
                }
            }
            let _ = std::fs::rename(&backup, &appimage_path);
            bail!("AppImage archive did not contain an .AppImage binary");
        }
        AssetFormat::LinuxDeb => {
            ensure!(infer::archive::is_deb(bytes), "invalid .deb package");
            install_linux_package(bytes, "dpkg", "-i", "deb")
        }
        AssetFormat::LinuxRpm => {
            ensure!(infer::archive::is_rpm(bytes), "invalid .rpm package");
            install_linux_package(bytes, "rpm", "-U", "rpm")
        }
        _ => bail!("unsupported Linux package format"),
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "dragonfly",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd"
))]
fn install_linux_package(
    bytes: &[u8],
    install_cmd: &str,
    install_arg: &str,
    ext: &str,
) -> Result<()> {
    let tmp_dir = tempfile::Builder::new()
        .prefix(&format!("koharu_{ext}_update"))
        .tempdir()?;
    let pkg_path = tmp_dir.path().join(format!("package.{ext}"));
    std::fs::write(&pkg_path, bytes)?;

    if let Ok(status) = std::process::Command::new("pkexec")
        .args([install_cmd, install_arg])
        .arg(&pkg_path)
        .status()
        && status.success()
    {
        return Ok(());
    }
    bail!("package installation failed or was cancelled")
}

fn parse_compare_status(status: &str) -> CommitComparisonStatus {
    match status {
        "identical" => CommitComparisonStatus::UpToDate,
        "ahead" => CommitComparisonStatus::Behind,
        "behind" => CommitComparisonStatus::Ahead,
        "diverged" => CommitComparisonStatus::Diverged,
        _ => CommitComparisonStatus::Unknown,
    }
}

/// Parses an RFC 3339 timestamp (`YYYY-MM-DDTHH:MM:SS[Z|±HH:MM]`) into UTC Unix seconds.
fn parse_rfc3339_utc_secs(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.len() < 20 {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: i64 = s.get(5..7)?.parse().ok()?;
    let day: i64 = s.get(8..10)?.parse().ok()?;
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    let min: i64 = s.get(14..16)?.parse().ok()?;
    let sec: i64 = s.get(17..19)?.parse().ok()?;
    let rest = s.get(19..)?;
    let tz_start = rest.find(['Z', 'z', '+', '-'])?;
    let tz = &rest[tz_start..];
    let offset_secs: i64 = if tz.eq_ignore_ascii_case("Z") {
        0
    } else if tz.len() >= 6 {
        let sign = if tz.starts_with('-') { -1 } else { 1 };
        let oh: i64 = tz.get(1..3)?.parse().ok()?;
        let om: i64 = tz.get(4..6)?.parse().ok()?;
        sign * (oh * 3600 + om * 60)
    } else {
        0
    };
    // Howard Hinnant's civil-from-days formula (UTC).
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hour * 3600 + min * 60 + sec - offset_secs)
}

const MAX_DIFF_PATCH_TOTAL_BYTES: usize = 160 * 1024;
const MAX_DIFF_PATCH_PER_FILE_BYTES: usize = 16 * 1024;

fn cap_diff_files(raw: Vec<GitHubDiffFile>) -> (Vec<DiffFile>, bool) {
    let mut total_patch_bytes = 0usize;
    let mut truncated = false;
    let files = raw
        .into_iter()
        .map(|f| {
            let patch = f.patch.and_then(|p| {
                if total_patch_bytes >= MAX_DIFF_PATCH_TOTAL_BYTES {
                    truncated = true;
                    return None;
                }
                let mut slice = p;
                if slice.len() > MAX_DIFF_PATCH_PER_FILE_BYTES {
                    let mut end = MAX_DIFF_PATCH_PER_FILE_BYTES;
                    while end > 0 && !slice.is_char_boundary(end) {
                        end -= 1;
                    }
                    slice.truncate(end);
                    slice.push_str("\n… (diff truncated)");
                    truncated = true;
                }
                total_patch_bytes += slice.len();
                Some(slice)
            });
            DiffFile {
                filename: f.filename,
                previous_filename: f.previous_filename,
                status: f.status,
                additions: f.additions,
                deletions: f.deletions,
                changes: f.changes,
                patch,
            }
        })
        .collect();
    (files, truncated)
}

fn run_git(dir: &Path, args: &[&str]) -> Result<String> {
    let output = std::process::Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .context("failed to run git")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("git {} failed: {}", args.join(" "), stderr.trim());
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn local_git_recent_commits(
    dir: &Path,
    repo: RepoKind,
    reference_sha: Option<&str>,
) -> Result<CommitCheck> {
    let (owner, name, branch) = repo.owner_repo();
    let candidates: Vec<String> = match repo {
        RepoKind::Fork => vec![
            format!("origin/{branch}"),
            branch.to_owned(),
            "HEAD".to_owned(),
        ],
        RepoKind::Upstream => vec![format!("upstream/{branch}"), format!("origin/{branch}")],
    };
    let target_ref = candidates
        .into_iter()
        .find(|candidate| run_git(dir, &["rev-parse", "--verify", candidate]).is_ok())
        .context("local repository has no matching branch ref")?;
    let log_out = run_git(
        dir,
        &[
            "log",
            "-n",
            "20",
            "--format=%H%x1f%s%x1f%b%x1f%an%x1f%cI%x1e",
            &target_ref,
        ],
    )?;
    let recent_commits: Vec<CommitInfo> = log_out
        .split('\x1e')
        .filter_map(|rec| {
            let rec = rec.trim();
            if rec.is_empty() {
                return None;
            }
            let fields: Vec<&str> = rec.split('\x1f').collect();
            if fields.len() < 5 {
                return None;
            }
            let sha = fields[0].trim().to_owned();
            Some(CommitInfo {
                short_sha: sha.chars().take(7).collect(),
                url: format!("https://github.com/{owner}/{name}/commit/{sha}"),
                sha,
                message: fields[1].trim().to_owned(),
                body: non_empty(fields[2]),
                author: fields[3].trim().to_owned(),
                date: fields[4].trim().to_owned(),
            })
        })
        .collect();
    let latest = recent_commits
        .first()
        .cloned()
        .context("local git log returned no commits")?;
    let (status, behind_by, ahead_by) = match reference_sha {
        Some(sha) if sha_matches(sha, &latest.sha) => {
            (CommitComparisonStatus::UpToDate, Some(0), Some(0))
        }
        Some(sha) => match run_git(
            dir,
            &[
                "rev-list",
                "--left-right",
                "--count",
                &format!("{sha}...{target_ref}"),
            ],
        ) {
            Ok(counts) => {
                let mut parts = counts.split_whitespace();
                let ahead = parts
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                let behind = parts
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                let status = match (ahead, behind) {
                    (0, 0) => CommitComparisonStatus::UpToDate,
                    (0, b) if b > 0 => CommitComparisonStatus::Behind,
                    (a, 0) if a > 0 => CommitComparisonStatus::Ahead,
                    _ => CommitComparisonStatus::Diverged,
                };
                (status, Some(behind), Some(ahead))
            }
            Err(_) => (CommitComparisonStatus::Unknown, None, None),
        },
        None => (CommitComparisonStatus::Unknown, None, None),
    };
    Ok(CommitCheck {
        latest,
        status,
        behind_by,
        ahead_by,
        compare_url: reference_sha
            .map(|sha| format!("https://github.com/{owner}/{name}/compare/{sha}...{branch}")),
        recent_commits,
    })
}

fn local_git_changelog(
    dir: &Path,
    repo: RepoKind,
    base: &str,
    head: &str,
    releases: Vec<ReleaseEntry>,
) -> Result<ChangelogDetails> {
    let remote_head = match repo {
        RepoKind::Fork => format!("origin/{head}"),
        RepoKind::Upstream => format!("upstream/{head}"),
    };
    let target_ref = if run_git(dir, &["rev-parse", "--verify", &remote_head]).is_ok() {
        remote_head
    } else {
        head.to_owned()
    };
    let range = format!("{base}..{target_ref}");
    let counts = run_git(
        dir,
        &[
            "rev-list",
            "--left-right",
            "--count",
            &format!("{base}...{target_ref}"),
        ],
    )?;
    let mut parts = counts.split_whitespace();
    let behind_by = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let ahead_by = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let status = match (ahead_by, behind_by) {
        (0, 0) => CommitComparisonStatus::UpToDate,
        (a, 0) if a > 0 => CommitComparisonStatus::Behind,
        (0, b) if b > 0 => CommitComparisonStatus::Ahead,
        _ => CommitComparisonStatus::Diverged,
    };
    let log_out = run_git(
        dir,
        &[
            "log",
            "-n",
            "100",
            "--format=%H%x1f%s%x1f%b%x1f%an%x1f%cI%x1e",
            &range,
        ],
    )?;
    let (owner, name, _) = repo.owner_repo();
    let commits: Vec<CommitInfo> = log_out
        .split('\x1e')
        .filter_map(|rec| {
            let rec = rec.trim();
            if rec.is_empty() {
                return None;
            }
            let fields: Vec<&str> = rec.split('\x1f').collect();
            if fields.len() < 5 {
                return None;
            }
            let sha = fields[0].trim().to_owned();
            Some(CommitInfo {
                short_sha: sha.chars().take(7).collect(),
                url: format!("https://github.com/{owner}/{name}/commit/{sha}"),
                sha,
                message: fields[1].trim().to_owned(),
                body: non_empty(fields[2]),
                author: fields[3].trim().to_owned(),
                date: fields[4].trim().to_owned(),
            })
        })
        .collect();

    let diff_range = format!("{base}...{target_ref}");
    let numstat = run_git(dir, &["diff", "--numstat", &diff_range]).unwrap_or_default();
    let raw_files: Vec<GitHubDiffFile> = numstat
        .lines()
        .take(100)
        .filter_map(|line| {
            let mut cols = line.split('\t');
            let adds = cols.next()?.parse::<u32>().unwrap_or(0);
            let dels = cols.next()?.parse::<u32>().unwrap_or(0);
            let filename = cols.next()?.to_owned();
            let patch = run_git(dir, &["diff", &diff_range, "--", &filename]).ok();
            Some(GitHubDiffFile {
                filename,
                previous_filename: None,
                status: "modified".to_owned(),
                additions: adds,
                deletions: dels,
                changes: adds + dels,
                patch,
            })
        })
        .collect();
    let (files, files_truncated) = cap_diff_files(raw_files);

    let total_commits = ahead_by.max(commits.len() as u32);
    Ok(ChangelogDetails {
        repo,
        base_ref: base.to_owned(),
        head_ref: head.to_owned(),
        status,
        ahead_by,
        behind_by,
        total_commits,
        commits,
        releases,
        files,
        truncated: files_truncated || ahead_by > 100,
    })
}

fn local_git_commit_detail(dir: &Path, repo: RepoKind, sha: &str) -> Result<CommitDetail> {
    let meta = run_git(
        dir,
        &["show", "-s", "--format=%H%x1f%s%x1f%b%x1f%an%x1f%cI", sha],
    )?;
    let fields: Vec<&str> = meta.split('\x1f').collect();
    ensure!(fields.len() >= 5, "commit not found locally");
    let full_sha = fields[0].trim().to_owned();
    let (owner, name, _) = repo.owner_repo();
    let commit = CommitInfo {
        short_sha: full_sha.chars().take(7).collect(),
        url: format!("https://github.com/{owner}/{name}/commit/{full_sha}"),
        sha: full_sha,
        message: fields[1].trim().to_owned(),
        body: non_empty(fields[2]),
        author: fields[3].trim().to_owned(),
        date: fields[4].trim().to_owned(),
    };
    let numstat = run_git(dir, &["show", "--numstat", "--format=", sha]).unwrap_or_default();
    let mut additions = 0u32;
    let mut deletions = 0u32;
    let mut raw_files = Vec::new();
    for line in numstat.lines() {
        let mut cols = line.split('\t');
        let Some(a) = cols.next() else { continue };
        let Some(d) = cols.next() else { continue };
        let Some(filename) = cols.next() else {
            continue;
        };
        let adds = a.parse::<u32>().unwrap_or(0);
        let dels = d.parse::<u32>().unwrap_or(0);
        additions = additions.saturating_add(adds);
        deletions = deletions.saturating_add(dels);
        let patch = run_git(dir, &["show", "--format=", sha, "--", filename]).ok();
        raw_files.push(GitHubDiffFile {
            filename: filename.to_owned(),
            previous_filename: None,
            status: "modified".to_owned(),
            additions: adds,
            deletions: dels,
            changes: adds + dels,
            patch,
        });
    }
    let (files, truncated) = cap_diff_files(raw_files);
    Ok(CommitDetail {
        commit,
        additions,
        deletions,
        total_changes: additions + deletions,
        files,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(name: &str) -> GitHubAsset {
        GitHubAsset {
            name: name.to_owned(),
            browser_download_url: format!("https://example.com/{name}"),
            size: 1234,
            digest: None,
        }
    }

    #[test]
    fn selects_best_asset_for_each_platform_from_release_matrix() {
        let assets = vec![
            asset("Koharu-0.117.0-1.aarch64.rpm"),
            asset("Koharu-0.117.0-1.aarch64.rpm.sig"),
            asset("Koharu-0.117.0-1.x86_64.rpm"),
            asset("Koharu_0.117.0_aarch64.app.tar.gz"),
            asset("Koharu_0.117.0_aarch64.app.tar.gz.sig"),
            asset("Koharu_0.117.0_aarch64.AppImage"),
            asset("Koharu_0.117.0_amd64.AppImage"),
            asset("Koharu_0.117.0_amd64.deb"),
            asset("Koharu_0.117.0_arm64.deb"),
            asset("Koharu_0.117.0_aarch64.dmg"),
            asset("Koharu_0.117.0_x64-setup.exe"),
            asset("Koharu_0.117.0_x64_en-US.msi"),
            asset("latest.json"),
        ];

        assert_eq!(
            select_release_asset(&assets, "macos", "aarch64", Some(BundleKind::App))
                .map(|(a, f)| (a.name, f)),
            Some((
                "Koharu_0.117.0_aarch64.app.tar.gz".to_owned(),
                AssetFormat::MacAppTarGz
            ))
        );
        assert_eq!(
            select_release_asset(&assets, "windows", "x86_64", Some(BundleKind::Nsis))
                .map(|(a, f)| (a.name, f)),
            Some((
                "Koharu_0.117.0_x64-setup.exe".to_owned(),
                AssetFormat::WindowsNsis
            ))
        );
        assert_eq!(
            select_release_asset(&assets, "windows", "x86_64", Some(BundleKind::Msi))
                .map(|(a, f)| (a.name, f)),
            Some((
                "Koharu_0.117.0_x64_en-US.msi".to_owned(),
                AssetFormat::WindowsMsi
            ))
        );
        assert_eq!(
            select_release_asset(&assets, "linux", "x86_64", Some(BundleKind::AppImage))
                .map(|(a, f)| (a.name, f)),
            Some((
                "Koharu_0.117.0_amd64.AppImage".to_owned(),
                AssetFormat::LinuxAppImage
            ))
        );
        assert_eq!(
            select_release_asset(&assets, "linux", "aarch64", Some(BundleKind::Deb))
                .map(|(a, f)| (a.name, f)),
            Some(("Koharu_0.117.0_arm64.deb".to_owned(), AssetFormat::LinuxDeb))
        );
        assert_eq!(
            select_release_asset(&assets, "linux", "aarch64", Some(BundleKind::Rpm))
                .map(|(a, f)| (a.name, f)),
            Some((
                "Koharu-0.117.0-1.aarch64.rpm".to_owned(),
                AssetFormat::LinuxRpm
            ))
        );
    }

    #[test]
    fn falls_back_to_dmg_when_app_tar_gz_absent() {
        let assets = vec![
            asset("Koharu_0.117.0_aarch64.dmg"),
            asset("Koharu_0.117.0_x64-setup.exe"),
        ];
        assert_eq!(
            select_release_asset(&assets, "macos", "aarch64", Some(BundleKind::App))
                .map(|(a, f)| (a.name, f)),
            Some(("Koharu_0.117.0_aarch64.dmg".to_owned(), AssetFormat::MacDmg))
        );
        assert_eq!(
            select_release_asset(&assets, "macos", "x86_64", Some(BundleKind::App)),
            None
        );
    }

    #[test]
    fn sha_matches_handles_short_and_full_shas_case_insensitively() {
        assert!(sha_matches(
            "c128141",
            "C128141c8010aed53a5bf419ad262f71328db2bd"
        ));
        assert!(!sha_matches(
            "c12814",
            "c128141c8010aed53a5bf419ad262f71328db2bd"
        ));
        assert!(!sha_matches(
            "deadbeef",
            "c128141c8010aed53a5bf419ad262f71328db2bd"
        ));
    }

    #[test]
    fn verifies_sha256_digests_strictly() {
        let mut hasher = Sha256::new();
        hasher.update(b"koharu");
        let digest = hasher.finalize();
        let hex = digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        assert!(verify_sha256(&format!("sha256:{hex}"), &digest).is_ok());
        assert!(verify_sha256("sha256:0000", &digest).is_err());
    }

    #[test]
    fn parses_github_commit_with_empty_author_object() {
        let raw = r#"{
            "sha": "b390c4caf760f5ff6c5353d0d8e02aaba8fb71a1",
            "html_url": "https://github.com/LegendZ69/koharu/commit/b390c4caf760f5ff6c5353d0d8e02aaba8fb71a1",
            "commit": {
                "message": "feat: multiple windows\n\nDetailed body\nSigned-off-by: bot <bot@example.com>\nCo-authored-by: helper <h@example.com>",
                "author": { "name": "LegendZ69", "date": "2026-11-10T06:27:35Z" },
                "committer": { "name": "LegendZ69", "date": "2026-11-10T06:27:35Z" }
            },
            "author": {}
        }"#;
        let item: GitHubCommitItem = serde_json::from_str(raw).unwrap();
        let commit = CommitInfo::from(item);
        assert_eq!(commit.short_sha, "b390c4c");
        assert_eq!(commit.author, "LegendZ69");
        assert_eq!(commit.message, "feat: multiple windows");
        assert_eq!(commit.body.as_deref(), Some("Detailed body"));
    }

    #[test]
    fn selects_highest_stable_semver_as_latest_release() {
        let build = BuildInfo {
            version: "0.117.0".to_owned(),
            commit: None,
            short_commit: None,
            branch: Some("better-koharu".to_owned()),
            commit_date: None,
            commit_message: None,
            upstream_base_commit: None,
            dirty: false,
            target: None,
            bundle_type: Some("app".to_owned()),
            can_install_in_app: true,
            is_dev: false,
            workspace_dir: None,
            has_local_git: false,
            local_commit: None,
            local_short_commit: None,
            local_branch: None,
            local_upstream_base_commit: None,
            local_dirty: false,
            local_ahead_of_build: false,
        };
        let current = Version::parse("0.117.0").ok();
        let make = |tag: &str, prerelease: bool| {
            build_release_entry(
                RepoKind::Upstream,
                GitHubRelease {
                    tag_name: tag.to_owned(),
                    name: Some(tag.to_owned()),
                    target_commitish: None,
                    body: None,
                    draft: false,
                    prerelease,
                    published_at: None,
                    html_url: format!("https://github.com/koharu-rs/koharu/releases/tag/{tag}"),
                    assets: vec![],
                },
                &build,
                current.as_ref(),
                None,
                true,
                "macos",
                "aarch64",
                Some(BundleKind::App),
            )
        };
        let releases = vec![
            make("0.123.0-rc.1", true),
            make("0.121.6", false),
            make("0.122.1", false),
        ];
        let latest = select_latest_release(&releases).unwrap();
        assert_eq!(latest.tag_name, "0.122.1");
        assert!(latest.is_newer_semver);
        assert!(latest.is_update_candidate);
    }

    #[test]
    fn parses_gh_hosts_yaml_oauth_token_for_github_com() {
        let yaml = r#"
enterprise.example.com:
    oauth_token: ghp_other
github.com:
    user: LegendZ69
    oauth_token: "gho_testtoken123456"
    git_protocol: https
"#;
        assert_eq!(
            parse_gh_hosts_oauth_token(yaml).as_deref(),
            Some("gho_testtoken123456")
        );
        assert_eq!(parse_gh_hosts_oauth_token("gitlab.com:\n  oauth_token: abc\n"), None);
    }

    #[test]
    fn detects_github_rate_limit_for_403_and_429() {
        assert!(is_rate_limited(
            StatusCode::FORBIDDEN,
            "API rate limit exceeded",
            false
        ));
        assert!(is_rate_limited(StatusCode::FORBIDDEN, "Forbidden", true));
        assert!(is_rate_limited(
            StatusCode::TOO_MANY_REQUESTS,
            "Too Many Requests",
            false
        ));
        assert!(!is_rate_limited(
            StatusCode::FORBIDDEN,
            "Resource not accessible",
            false
        ));
    }

    #[test]
    fn prefers_matching_cef_delta_asset_on_macos_app_bundle() {
        let assets = vec![
            asset("Better_Koharu_GCP_0.122.6_aarch64.app.tar.gz"),
            asset("Better_Koharu_GCP_cef156.6.1_aarch64.app-delta.tar.gz"),
        ];

        // Matching installed CEF version selects the tiny delta asset.
        assert_eq!(
            select_release_asset_with_cef(
                &assets,
                "macos",
                "aarch64",
                Some(BundleKind::App),
                Some("156.6.1"),
            )
            .map(|(a, f)| (a.name, f)),
            Some((
                "Better_Koharu_GCP_cef156.6.1_aarch64.app-delta.tar.gz".to_owned(),
                AssetFormat::MacAppDeltaTarGz
            ))
        );

        // Mismatched CEF version falls back cleanly to the full .app.tar.gz.
        assert_eq!(
            select_release_asset_with_cef(
                &assets,
                "macos",
                "aarch64",
                Some(BundleKind::App),
                Some("157.0.0"),
            )
            .map(|(a, f)| (a.name, f)),
            Some((
                "Better_Koharu_GCP_0.122.6_aarch64.app.tar.gz".to_owned(),
                AssetFormat::MacAppTarGz
            ))
        );

        // Standalone / unpackaged downloads ignore deltas and pick the full archive.
        assert_eq!(
            select_release_asset_with_cef(
                &assets,
                "macos",
                "aarch64",
                Some(BundleKind::App),
                None,
            )
            .map(|(a, f)| (a.name, f)),
            Some((
                "Better_Koharu_GCP_0.122.6_aarch64.app.tar.gz".to_owned(),
                AssetFormat::MacAppTarGz
            ))
        );
    }

    #[test]
    fn extracts_commit_sha_from_nightly_release_body_and_surfaces_fork_nightly() {
        assert_eq!(
            extract_commit_from_release_body(Some(
                "Automated build\n\ncommit: abcdef1234567890abcdef1234567890abcdef12\n"
            ))
            .as_deref(),
            Some("abcdef1234567890abcdef1234567890abcdef12")
        );

        let build = BuildInfo {
            version: "0.122.5".to_owned(),
            commit: Some("1111111111111111111111111111111111111111".to_owned()),
            short_commit: Some("1111111".to_owned()),
            branch: Some("better-koharu".to_owned()),
            commit_date: Some("2026-12-15T10:00:00Z".to_owned()),
            commit_message: None,
            upstream_base_commit: None,
            dirty: false,
            target: None,
            bundle_type: Some("app".to_owned()),
            can_install_in_app: true,
            is_dev: false,
            workspace_dir: None,
            has_local_git: false,
            local_commit: None,
            local_short_commit: None,
            local_branch: None,
            local_upstream_base_commit: None,
            local_dirty: false,
            local_ahead_of_build: false,
        };
        let check = CommitCheck {
            latest: CommitInfo {
                sha: "2222222222222222222222222222222222222222".to_owned(),
                short_sha: "2222222".to_owned(),
                message: "Fast updater".to_owned(),
                body: None,
                author: "LegendZ69".to_owned(),
                date: "2026-12-15T12:00:00Z".to_owned(),
                url: String::new(),
            },
            status: CommitComparisonStatus::Behind,
            behind_by: Some(1),
            ahead_by: Some(0),
            compare_url: None,
            recent_commits: vec![
                CommitInfo {
                    sha: "2222222222222222222222222222222222222222".to_owned(),
                    short_sha: "2222222".to_owned(),
                    message: "Fast updater".to_owned(),
                    body: None,
                    author: "LegendZ69".to_owned(),
                    date: "2026-12-15T12:00:00Z".to_owned(),
                    url: String::new(),
                },
                CommitInfo {
                    sha: "1111111111111111111111111111111111111111".to_owned(),
                    short_sha: "1111111".to_owned(),
                    message: "Current".to_owned(),
                    body: None,
                    author: "LegendZ69".to_owned(),
                    date: "2026-12-15T10:00:00Z".to_owned(),
                    url: String::new(),
                },
            ],
        };
        let current = Version::parse("0.122.5").ok();
        let stable = build_release_entry(
            RepoKind::Fork,
            GitHubRelease {
                tag_name: "0.122.5".to_owned(),
                name: Some("0.122.5".to_owned()),
                target_commitish: Some("1111111111111111111111111111111111111111".to_owned()),
                body: None,
                draft: false,
                prerelease: false,
                published_at: Some("2026-12-15T10:05:00Z".to_owned()),
                html_url: String::new(),
                assets: vec![asset("Better_Koharu_GCP_0.122.5_aarch64.app.tar.gz")],
            },
            &build,
            current.as_ref(),
            Some(&check),
            false,
            "macos",
            "aarch64",
            Some(BundleKind::App),
        );
        let nightly = build_release_entry(
            RepoKind::Fork,
            GitHubRelease {
                tag_name: "nightly".to_owned(),
                name: Some("Nightly".to_owned()),
                target_commitish: Some("better-koharu".to_owned()),
                body: Some("commit: 2222222222222222222222222222222222222222".to_owned()),
                draft: false,
                prerelease: true,
                published_at: Some("2026-12-15T12:05:00Z".to_owned()),
                html_url: String::new(),
                assets: vec![asset("Better_Koharu_GCP_0.122.5_aarch64.app.tar.gz")],
            },
            &build,
            current.as_ref(),
            Some(&check),
            false,
            "macos",
            "aarch64",
            Some(BundleKind::App),
        );

        assert!(stable.is_current);
        assert!(!stable.is_update_candidate);
        assert!(nightly.is_update_candidate);
        let selected = select_latest_release(&[nightly, stable]).unwrap();
        assert_eq!(selected.tag_name, "nightly");
    }

    #[test]
    fn macos_signing_identity_preserves_running_authority_or_picks_preferred_cert() {
        let stdout = r#"
  1) FADFFF7BDEBD03C916A1C89A3FDB2105E024629B "Apple Development: user@example.com (TEAM123)"
  2) 0123456789ABCDEF0123456789ABCDEF01234567 "Developer ID Application: Example Corp (TEAM999)"
     2 valid identities found
"#;
        let parsed = parse_codesigning_identities(stdout);
        assert_eq!(parsed.len(), 2);
        assert_eq!(
            parsed[0],
            (
                "FADFFF7BDEBD03C916A1C89A3FDB2105E024629B".to_owned(),
                "Apple Development: user@example.com (TEAM123)".to_owned()
            )
        );

        let stderr = "Executable=/Applications/Better Koharu.app/Contents/MacOS/koharu\nAuthority=Apple Development: user@example.com (TEAM123)\nAuthority=Apple Worldwide Developer Relations Certification Authority\n";
        let running = parse_codesign_authority(stderr);
        assert_eq!(
            running.as_deref(),
            Some("Apple Development: user@example.com (TEAM123)")
        );

        // Matches running app's authority even when a Developer ID cert also exists.
        assert_eq!(
            select_macos_signing_identity(running.as_deref(), &parsed),
            Some(parsed[0].clone())
        );
        // When running app was ad-hoc (no Authority), prefers Developer ID > Apple Development.
        assert_eq!(
            select_macos_signing_identity(None, &parsed),
            Some(parsed[1].clone())
        );
        assert_eq!(select_macos_signing_identity(None, &[]), None);
    }
}

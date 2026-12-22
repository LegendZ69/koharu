//! Curated extension checker, mirror tracker, version history, and updater
//! across EverythingMoe (Manga Raws + Manhwa Raws), FMHY Reading (#Manga stars),
//! Koharu's built-in `koharu-extensions`, and local Better AnymeX Mihon extensions.

use std::{
    collections::{HashMap, HashSet},
    io::Read as _,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, anyhow, bail};
use flate2::read::GzDecoder;
use futures::future::join_all;
use koharu_extensions::EXTENSIONS;
use serde::{Deserialize, Serialize};
use specta::Type;
use url::Url;

const BROWSER_USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const GITHUB_USER_AGENT: &str = concat!("BetterKoharu/", env!("CARGO_PKG_VERSION"));
const HISTORY_FILE_NAME: &str = "extension-checker-history.json";
const MAX_SNAPSHOTS: usize = 60;

const ANYMEX_CONFIGURED_REPOS_FILE: &str = "configured_manga_repos.json";

const DEFAULT_MIHON_REPOS: &[(&str, &str)] = &[
    (
        "keiyoushi/extensions",
        "https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb",
    ),
    (
        "mojuru/cursed-manga-repo",
        "https://raw.githubusercontent.com/mojuru/cursed-manga-repo/repo/index.pb",
    ),
    (
        "FelipeGFA/extensoes",
        "https://raw.githubusercontent.com/FelipeGFA/extensoes/refs/heads/repo/index.pb",
    ),
    (
        "itsme-arty/its-me-extensions-repo",
        "https://raw.githubusercontent.com/itsme-arty/its-me-extensions-repo/main/repo/index.min.json",
    ),
    (
        "LittleSurvival/copymanga-copy20",
        "https://raw.githubusercontent.com/LittleSurvival/copymanga-copy20/repo/index.min.json",
    ),
    (
        "Kareadita/tach-extension",
        "https://raw.githubusercontent.com/Kareadita/tach-extension/repo/index.min.json",
    ),
    (
        "Suwayomi/tachiyomi-extension",
        "https://raw.githubusercontent.com/Suwayomi/tachiyomi-extension/repo/index.pb",
    ),
    (
        "Nyora-Manga/nyora-mihon",
        "https://raw.githubusercontent.com/Nyora-Manga/nyora-mihon/main/index.min.json",
    ),
];

const COMMUNITY_HOSTS: &[&str] = &[
    "t.me",
    "telegram.me",
    "discord.gg",
    "discord.com",
    "discordapp.com",
    "reddit.com",
    "old.reddit.com",
    "twitter.com",
    "x.com",
    "bsky.app",
    "github.com",
    "matrix.to",
    "fuckdm.ca",
    "rentry.org",
    "rentry.co",
];

const COMMUNITY_LABEL_TOKENS: &[&str] = &[
    "telegram",
    "discord",
    "reddit",
    "subreddit",
    "matrix",
    "wiki",
    "downloader",
    "note",
    "domain index",
    "domains",
    "twitter",
    "bluesky",
];

const TWO_PART_TLDS: &[&str] = &[
    "co.jp", "ne.jp", "or.jp", "co.kr", "or.kr", "co.uk", "org.uk", "com.br", "com.cn", "com.tw",
    "com.hk", "com.au", "com.sg", "com.mx", "co.id", "com.tr", "com.vn", "com.ua",
];

const TRIVIAL_SUBDOMAINS: &[&str] = &[
    "www", "m", "mobile", "old", "prod", "web", "cn", "en", "jp", "ja", "ko", "kr", "app", "ww",
    "ww1", "ww2", "ww3", "ww4", "ww5", "ww6", "ww7", "ww8", "ww9", "mg", "my",
];

const GENERIC_STEMS: &[&str] = &[
    "raw", "raws", "manga", "manhwa", "manhua", "comic", "comics", "toon", "toons", "read",
    "reader", "book", "books", "site", "web", "app", "home", "link", "news", "blog", "free",
    "best", "plus", "live", "info", "page", "wiki", "cloud", "index", "mirror", "mirrors",
    "rawmanga", "domain", "nyaa",
];

const KNOWN_LOCAL_ONLY_SUFFIXES: &[&str] = &["local", "localsource", "nyoralocal", "nyoralocal18"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub enum CuratedSourceId {
    EverythingMoeMangaRaws,
    EverythingMoeManhwaRaws,
    FmhyMangaStars,
    FmhyNonEnglishManga,
    FmhyNonEnglishJapaneseReading,
    ClarasGuideRawMangaz,
    WotakuManga,
    JustIndexManga,
}

impl CuratedSourceId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EverythingMoeMangaRaws => "everythingmoe_manga_raws",
            Self::EverythingMoeManhwaRaws => "everythingmoe_manhwa_raws",
            Self::FmhyMangaStars => "fmhy_manga_stars",
            Self::FmhyNonEnglishManga => "fmhy_non_english_manga",
            Self::FmhyNonEnglishJapaneseReading => "fmhy_non_english_japanese_reading",
            Self::ClarasGuideRawMangaz => "claras_guide_rawmangaz",
            Self::WotakuManga => "wotaku_manga",
            Self::JustIndexManga => "justindex_manga",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::EverythingMoeMangaRaws => "EM Manga Raws",
            Self::EverythingMoeManhwaRaws => "EM Manhwa Raws",
            Self::FmhyMangaStars => "FMHY ★ Manga",
            Self::FmhyNonEnglishManga => "FMHY ZH Manga",
            Self::FmhyNonEnglishJapaneseReading => "FMHY JP 読書",
            Self::ClarasGuideRawMangaz => "Clara's Raws",
            Self::WotakuManga => "Wotaku Manga",
            Self::JustIndexManga => "JustIndex",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct CuratedMirrorLink {
    pub label: String,
    pub url: String,
    pub retired: bool,
    pub is_community: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct CuratedSiteEntry {
    pub id: String,
    pub source_id: CuratedSourceId,
    pub slug: String,
    pub name: String,
    pub primary_url: String,
    pub icon_url: Option<String>,
    pub rank: Option<u32>,
    pub is_new: bool,
    pub is_starred: bool,
    pub note: Option<String>,
    pub positives: Vec<String>,
    pub negatives: Vec<String>,
    pub mirrors: Vec<CuratedMirrorLink>,
}

impl CuratedSiteEntry {
    pub fn active_mirrors(&self) -> Vec<&CuratedMirrorLink> {
        self.mirrors
            .iter()
            .filter(|m| !m.retired && !m.is_community)
            .collect()
    }

    pub fn retired_mirrors(&self) -> Vec<&CuratedMirrorLink> {
        self.mirrors
            .iter()
            .filter(|m| m.retired && !m.is_community)
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct MatchedExtensionRecord {
    pub stable_key: String,
    pub pkg_name: Option<String>,
    pub source_id: Option<String>,
    pub name: String,
    pub lang: String,
    pub base_url: Option<String>,
    pub icon_url: Option<String>,
    pub repo_url: Option<String>,
    pub installed_version: Option<String>,
    pub latest_version: Option<String>,
    pub is_installed: bool,
    pub has_update: bool,
    pub is_removed_from_repo: bool,
    pub is_builtin_koharu: bool,
    pub matched_via: String,
    pub matched_url: Option<String>,
    pub domain_drifted: bool,
    pub curated_site_name: Option<String>,
    pub curated_source_id: Option<CuratedSourceId>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct CuratedSiteCheckResult {
    pub entry: CuratedSiteEntry,
    pub matches: Vec<MatchedExtensionRecord>,
    pub is_newly_added_to_list: bool,
    pub added_mirrors: Vec<String>,
    pub removed_mirrors: Vec<String>,
    pub primary_url_changed_from: Option<String>,
    pub supported_by_koharu_gallery: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub enum RemovedReason {
    DroppedFromCuratedList,
    RemovedFromRepo,
    DroppedAndRemovedFromRepo,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct RemovedExtensionRecord {
    pub reason: RemovedReason,
    pub title: String,
    pub site_id: Option<String>,
    pub source_id: Option<CuratedSourceId>,
    pub primary_url: Option<String>,
    pub last_seen_at: Option<String>,
    pub mirrors: Vec<CuratedMirrorLink>,
    pub extension: Option<MatchedExtensionRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct UnlistedExtensionRecord {
    pub extension: MatchedExtensionRecord,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct SourceErrorItem {
    pub source_id: CuratedSourceId,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct BuiltinSiteInfo {
    pub id: String,
    pub name: String,
    pub matched_curated_names: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ExtensionUpstreamCommit {
    pub repo_slug: String,
    pub label: String,
    pub sha: String,
    pub short_sha: String,
    pub message: String,
    pub author: String,
    pub date: String,
    pub html_url: String,
    pub is_fmhy: bool,
    pub is_koharu_extensions: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct BuiltinExtensionsStatus {
    pub pinned_rev: String,
    pub latest_rev: Option<String>,
    pub latest_date: Option<String>,
    pub latest_message: Option<String>,
    pub behind_count: u32,
    pub can_update_local_workspace: bool,
    pub builtin_sites: Vec<BuiltinSiteInfo>,
    pub recent_commits: Vec<ExtensionUpstreamCommit>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ExtensionCheckerReport {
    pub checked_at: String,
    pub anymex_detected: bool,
    pub anymex_extensions_dir: Option<String>,
    pub source_errors: Vec<SourceErrorItem>,
    pub curated_results: Vec<CuratedSiteCheckResult>,
    pub updates: Vec<MatchedExtensionRecord>,
    pub missing_installable: Vec<CuratedSiteCheckResult>,
    pub removed: Vec<RemovedExtensionRecord>,
    pub mirror_results: Vec<CuratedSiteCheckResult>,
    pub unlisted: Vec<UnlistedExtensionRecord>,
    pub builtin_status: BuiltinExtensionsStatus,
    pub total_curated_sites: u32,
    pub total_mirrors: u32,
    pub installed_curated_count: u32,
    pub missing_extension_count: u32,
    pub new_since_last_snapshot_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotSiteRecord {
    pub id: String,
    pub source_id: CuratedSourceId,
    pub name: String,
    pub primary_url: String,
    pub active_mirrors: Vec<String>,
    pub retired_mirrors: Vec<String>,
    pub matched_ext_keys: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotExtensionRecord {
    pub key: String,
    pub pkg_name: Option<String>,
    pub name: String,
    pub lang: String,
    pub version: String,
    pub latest_version: Option<String>,
    pub base_url: Option<String>,
    pub repo_url: Option<String>,
    pub in_curated_list: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct HistoryChangeItem {
    pub kind: String,
    pub title: String,
    pub detail: String,
    pub url: Option<String>,
    pub source_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct CheckerHistorySnapshot {
    pub id: String,
    pub timestamp: String,
    pub trigger: String,
    pub summary: String,
    pub changes: Vec<HistoryChangeItem>,
    #[serde(default)]
    pub sites: Vec<SnapshotSiteRecord>,
    #[serde(default)]
    pub extensions: Vec<SnapshotExtensionRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ExtensionCheckerState {
    pub report: Option<ExtensionCheckerReport>,
    pub history: Vec<CheckerHistorySnapshot>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct ExtensionActionResult {
    pub ok: bool,
    pub message: String,
    pub delegated_to_anymex: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct BuiltinUpdateResult {
    pub updated: bool,
    pub previous_rev: String,
    pub new_rev: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HistoryFilePayload {
    version: u32,
    updated_at: String,
    snapshots: Vec<CheckerHistorySnapshot>,
}

#[derive(Clone, Debug)]
struct RepoExtensionInfo {
    pkg: String,
    name: String,
    lang: String,
    version: String,
    icon_url: Option<String>,
    repo_url: String,
    base_urls: Vec<String>,
}

#[derive(Clone, Debug)]
struct InstalledJarInfo {
    pkg: String,
    name: String,
    lang: String,
    version: String,
    jar_path: PathBuf,
}

#[derive(Clone, Debug)]
struct ParsedHostInfo {
    full_host: String,
    normalized_host: String,
    registrable_domain: String,
    sld: String,
    meaningful_subdomain: Option<String>,
    rotating_stem: Option<String>,
}

#[derive(Clone, Debug)]
struct PoolEntry {
    key: String,
    pkg_name: Option<String>,
    source_id: Option<String>,
    name: String,
    lang: String,
    icon_url: Option<String>,
    repo_url: Option<String>,
    installed_version: Option<String>,
    latest_version: Option<String>,
    is_installed: bool,
    is_builtin_koharu: bool,
    urls: Vec<String>,
    hosts: Vec<ParsedHostInfo>,
    normalized_name: String,
    pkg_suffix: Option<String>,
}

impl PoolEntry {
    fn has_update(&self) -> bool {
        if !self.is_installed || self.is_builtin_koharu {
            return false;
        }
        match (&self.installed_version, &self.latest_version) {
            (Some(inst), Some(latest)) => compare_versions(inst, latest).is_lt(),
            _ => false,
        }
    }

    fn primary_url(&self) -> Option<String> {
        self.urls.first().cloned()
    }

    fn add_url(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        if !self.urls.iter().any(|u| u.eq_ignore_ascii_case(trimmed)) {
            self.urls.push(trimmed.to_owned());
            if let Some(info) = parse_host_info(trimmed) {
                self.hosts.push(info);
            }
        }
    }
}

fn http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .user_agent(BROWSER_USER_AGENT)
        .build()?)
}

fn github_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .user_agent(GITHUB_USER_AGENT)
        .build()?)
}

fn now_iso_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_unix_iso(secs)
}

fn format_unix_iso(secs: u64) -> String {
    // Civil date conversion from Unix timestamp (Howard Hinnant's algorithm).
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn clean_display_text(raw: &str) -> String {
    let stripped = raw
        .replace(['\u{2060}', '\u{200B}', '\u{FEFF}'], "")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn slugify(raw: &str) -> String {
    let cleaned = clean_display_text(raw).to_lowercase();
    let mut out = String::new();
    let mut prev_us = false;
    for ch in cleaned.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "site".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn normalize_identifier(raw: &str) -> String {
    raw.replace('\u{2060}', "")
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

fn extract_pkg_suffix(pkg: &str) -> Option<String> {
    let last = pkg.trim().to_lowercase().rsplit('.').next()?.to_owned();
    let cleaned: String = last.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    (!cleaned.is_empty()).then_some(cleaned)
}

fn norm_url(raw: &str) -> String {
    raw.trim().to_lowercase().trim_end_matches('/').to_owned()
}

pub fn is_community_or_index_link(label: &str, url: &str) -> bool {
    let lower_label = label.trim().to_lowercase();
    if COMMUNITY_LABEL_TOKENS
        .iter()
        .any(|token| lower_label == *token || lower_label.contains(token))
    {
        return true;
    }
    if let Ok(parsed) = Url::parse(url.trim())
        && let Some(host) = parsed.host_str()
    {
        let h = host.to_lowercase();
        let h = h.strip_prefix("www.").unwrap_or(&h);
        if COMMUNITY_HOSTS
            .iter()
            .any(|c| h == *c || h.ends_with(&format!(".{c}")))
        {
            return true;
        }
    }
    false
}

fn compare_versions(a: &str, b: &str) -> std::cmp::Ordering {
    let parse_parts = |s: &str| -> Vec<u64> {
        let cleaned: String = s
            .chars()
            .filter(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        cleaned
            .split('.')
            .filter(|p| !p.is_empty())
            .map(|p| p.parse::<u64>().unwrap_or(0))
            .collect()
    };
    let pa = parse_parts(a);
    let pb = parse_parts(b);
    let max_len = pa.len().max(pb.len());
    for i in 0..max_len {
        let va = pa.get(i).copied().unwrap_or(0);
        let vb = pb.get(i).copied().unwrap_or(0);
        match va.cmp(&vb) {
            std::cmp::Ordering::Equal => continue,
            other => return other,
        }
    }
    std::cmp::Ordering::Equal
}

fn is_numeric_subdomain(label: &str) -> bool {
    let bytes = label.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes.iter().all(|b| b.is_ascii_digit()) {
        return true;
    }
    bytes.len() >= 2
        && bytes[0].is_ascii_lowercase()
        && bytes[1..].iter().all(|b| b.is_ascii_digit())
}

fn parse_host_info(raw_url: &str) -> Option<ParsedHostInfo> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let with_scheme = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_owned()
    } else if trimmed.starts_with("//") {
        format!("https:{trimmed}")
    } else {
        format!("https://{trimmed}")
    };
    let parsed = Url::parse(&with_scheme).ok()?;
    let full_host = parsed.host_str()?.trim().to_lowercase();
    if !full_host.contains('.') {
        return None;
    }
    let labels: Vec<&str> = full_host.split('.').filter(|l| !l.is_empty()).collect();
    if labels.len() < 2 {
        return None;
    }

    let last_two = format!("{}.{}", labels[labels.len() - 2], labels[labels.len() - 1]);
    let tld_count = if labels.len() >= 3 && TWO_PART_TLDS.contains(&last_two.as_str()) {
        2
    } else {
        1
    };
    if labels.len() <= tld_count {
        return None;
    }
    let sld_index = labels.len() - tld_count - 1;
    let sld = labels[sld_index].to_owned();
    let registrable_domain = labels[sld_index..].join(".");
    let sub_labels = &labels[..sld_index];

    let kept_subs: Vec<&str> = sub_labels
        .iter()
        .copied()
        .filter(|label| !TRIVIAL_SUBDOMAINS.contains(label) && !is_numeric_subdomain(label))
        .collect();
    let meaningful_subdomain = (!kept_subs.is_empty()).then(|| kept_subs.join("."));
    let normalized_host = match &meaningful_subdomain {
        Some(sub) => format!("{sub}.{registrable_domain}"),
        None => registrable_domain.clone(),
    };

    let rotating_stem = if !sld.starts_with("xn--") {
        let stripped = sld.trim_matches(|c: char| c.is_ascii_digit());
        if stripped.len() >= 4 && stripped != sld && !GENERIC_STEMS.contains(&stripped) {
            Some(stripped.to_owned())
        } else {
            None
        }
    } else {
        None
    };

    Some(ParsedHostInfo {
        full_host,
        normalized_host,
        registrable_domain,
        sld,
        meaningful_subdomain,
        rotating_stem,
    })
}

fn extract_curated_name_tokens(name: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut seen = HashSet::new();
    let cleaned = name.replace('\u{2060}', "");

    let mut rest = cleaned.as_str();
    while let Some(open) = rest.find('(') {
        let after = &rest[open + 1..];
        if let Some(close) = after.find(')') {
            let inner = normalize_identifier(&after[..close]);
            if inner.len() >= 4
                && !GENERIC_STEMS.contains(&inner.as_str())
                && seen.insert(inner.clone())
            {
                tokens.push(inner);
            }
            rest = &after[close + 1..];
        } else {
            break;
        }
    }

    let mut outside = String::new();
    let mut depth = 0usize;
    for ch in cleaned.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => outside.push(ch),
            _ => {}
        }
    }
    let base = normalize_identifier(&outside);
    if base.len() >= 4 && !GENERIC_STEMS.contains(&base.as_str()) {
        if seen.insert(base.clone()) {
            tokens.push(base.clone());
        }
        if base.ends_with('s') && base.len() >= 6 {
            let singular = base[..base.len() - 1].to_owned();
            if !GENERIC_STEMS.contains(&singular.as_str()) && seen.insert(singular.clone()) {
                tokens.push(singular);
            }
        }
    }
    tokens
}

fn strip_html_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    clean_display_text(&out)
}

fn extract_attr(tag_html: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pattern = format!("{attr}={quote}");
        if let Some(idx) = tag_html.find(&pattern) {
            let rest = &tag_html[idx + pattern.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(rest[..end].to_owned());
            }
        }
    }
    None
}

fn parse_everythingmoe_altlinks(raw: Option<&str>, retired: bool) -> Vec<CuratedMirrorLink> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for chunk in raw.split('#') {
        let trimmed = chunk.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((raw_label, raw_url)) = trimmed.split_once("<<") else {
            continue;
        };
        let label = clean_display_text(raw_label);
        let url = raw_url.trim().to_owned();
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            continue;
        }
        if !seen.insert(norm_url(&url)) {
            continue;
        }
        let display_label = if label.is_empty() {
            Url::parse(&url)
                .ok()
                .and_then(|u| u.host_str().map(str::to_owned))
                .unwrap_or_else(|| url.clone())
        } else {
            label
        };
        let is_community = is_community_or_index_link(&display_label, &url);
        out.push(CuratedMirrorLink {
            label: display_label,
            url,
            retired,
            is_community,
        });
    }
    out
}

pub fn parse_everythingmoe_section(
    html: &str,
    main_json: &serde_json::Map<String, serde_json::Value>,
    source_id: CuratedSourceId,
    filter_tag: &str,
) -> Vec<CuratedSiteEntry> {
    let target_filter = filter_tag.trim().to_lowercase();
    let mut entries = Vec::new();
    let mut seen_slugs = HashSet::new();

    // Split on `<div ` blocks containing `class="section-item`.
    let mut search_from = 0usize;
    while let Some(rel_idx) = html[search_from..].find("class=\"section-item") {
        let class_pos = search_from + rel_idx;
        let div_start = match html[..class_pos].rfind("<div") {
            Some(pos) => pos,
            None => {
                search_from = class_pos + 18;
                continue;
            }
        };
        let open_end = match html[div_start..].find('>') {
            Some(off) => div_start + off,
            None => break,
        };
        let open_tag = &html[div_start..=open_end];
        let next_div = html[open_end + 1..]
            .find("class=\"section-item")
            .map(|off| {
                let abs = open_end + 1 + off;
                html[open_end + 1..abs]
                    .rfind("<div")
                    .map(|d| open_end + 1 + d)
                    .unwrap_or(abs)
            })
            .unwrap_or(html.len());
        let body = &html[open_end + 1..next_div];
        search_from = next_div;

        let raw_filter = extract_attr(open_tag, "data-filter").unwrap_or_default();
        let has_filter = target_filter.is_empty()
            || raw_filter
                .split(',')
                .any(|t| t.trim().eq_ignore_ascii_case(&target_filter));
        if !has_filter {
            continue;
        }

        let Some(a_start) = body.find("<a ") else {
            continue;
        };
        let Some(a_open_end) = body[a_start..].find('>') else {
            continue;
        };
        let a_tag = &body[a_start..=a_start + a_open_end];
        let a_inner_start = a_start + a_open_end + 1;
        let Some(a_close) = body[a_inner_start..].find("</a>") else {
            continue;
        };
        let a_inner = &body[a_inner_start..a_inner_start + a_close];

        let primary_url = extract_attr(a_tag, "data-link")
            .or_else(|| extract_attr(a_tag, "href"))
            .unwrap_or_default()
            .trim()
            .to_owned();
        if !(primary_url.starts_with("http://") || primary_url.starts_with("https://")) {
            continue;
        }

        let name = strip_html_tags(a_inner);
        let href = extract_attr(a_tag, "href").unwrap_or_default();
        let slug = href
            .split("/s/")
            .nth(1)
            .map(|s| {
                s.split(['/', '?', '#'])
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_owned()
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| slugify(&name));
        if slug.is_empty() || !seen_slugs.insert(slug.clone()) {
            continue;
        }

        let icon_url = a_inner
            .find("<img")
            .and_then(|pos| a_inner[pos..].find('>').map(|e| &a_inner[pos..=pos + e]))
            .and_then(|img_tag| extract_attr(img_tag, "src"))
            .filter(|s| !s.trim().is_empty());
        let rank = extract_attr(open_tag, "data-rank").and_then(|r| r.trim().parse::<u32>().ok());
        let is_new = body.contains("newtag");

        let meta = main_json.get(&slug).and_then(|v| v.as_object());
        let positives = meta
            .and_then(|m| m.get("positive"))
            .and_then(|v| v.as_str())
            .map(|s| {
                s.split('#')
                    .map(clean_display_text)
                    .filter(|p| !p.is_empty())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let negatives = meta
            .and_then(|m| m.get("negative"))
            .and_then(|v| v.as_str())
            .map(|s| {
                s.split('#')
                    .map(clean_display_text)
                    .filter(|p| !p.is_empty())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let note = meta
            .and_then(|m| m.get("info"))
            .and_then(|v| v.as_str())
            .map(clean_display_text)
            .filter(|s| !s.is_empty());

        let mut mirrors = Vec::new();
        let mut seen_urls = HashSet::new();
        seen_urls.insert(norm_url(&primary_url));
        for m in parse_everythingmoe_altlinks(
            meta.and_then(|m| m.get("altlink")).and_then(|v| v.as_str()),
            false,
        )
        .into_iter()
        .chain(parse_everythingmoe_altlinks(
            meta.and_then(|m| m.get("ex-altlink"))
                .and_then(|v| v.as_str()),
            true,
        )) {
            if seen_urls.insert(norm_url(&m.url)) {
                mirrors.push(m);
            }
        }

        entries.push(CuratedSiteEntry {
            id: format!("{}:{slug}", source_id.as_str()),
            source_id,
            slug: slug.clone(),
            name: if name.is_empty() { slug } else { name },
            primary_url,
            icon_url,
            rank,
            is_new,
            is_starred: false,
            note,
            positives,
            negatives,
            mirrors,
        });
    }

    entries
}

fn extract_markdown_links(line: &str) -> Vec<(String, String)> {
    let mut links = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let Some(close_bracket) = line[i + 1..].find(']') else {
                break;
            };
            let label_end = i + 1 + close_bracket;
            if line[label_end + 1..].starts_with('(')
                && let Some(close_paren) = line[label_end + 2..].find(')')
            {
                let label = clean_display_text(&line[i + 1..label_end]);
                let url = line[label_end + 2..label_end + 2 + close_paren]
                    .trim()
                    .to_owned();
                if url.starts_with("http://") || url.starts_with("https://") {
                    links.push((label, url));
                }
                i = label_end + 2 + close_paren + 1;
                continue;
            }
        }
        i += 1;
    }
    links
}

pub fn parse_fmhy_manga_markdown(markdown: &str) -> Vec<CuratedSiteEntry> {
    let mut in_manga = false;
    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;

    for raw_line in markdown.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with('#') {
            let hashes = trimmed.chars().take_while(|c| *c == '#').count();
            if (1..=4).contains(&hashes) {
                let heading =
                    clean_display_text(&trimmed[hashes..].replace('▷', "")).to_lowercase();
                if heading == "manga" {
                    in_manga = true;
                    continue;
                } else if in_manga {
                    break;
                }
            }
        }
        if !in_manga {
            continue;
        }
        if !(trimmed.starts_with('*') || trimmed.starts_with('-')) || !trimmed.contains('⭐') {
            continue;
        }

        let links = extract_markdown_links(trimmed);
        let Some((primary_name, primary_url)) = links.first().cloned() else {
            continue;
        };
        if primary_name.is_empty() {
            continue;
        }
        let slug = slugify(&primary_name);
        let id = format!("{}:{slug}", CuratedSourceId::FmhyMangaStars.as_str());
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        rank += 1;

        let mut mirrors = Vec::new();
        let mut seen_urls = HashSet::new();
        seen_urls.insert(norm_url(&primary_url));
        for (label, url) in links.into_iter().skip(1) {
            if !seen_urls.insert(norm_url(&url)) {
                continue;
            }
            let is_mirror_page = label.eq_ignore_ascii_case("mirrors");
            let is_community = !is_mirror_page && is_community_or_index_link(&label, &url);
            let display_label = if label.is_empty() {
                Url::parse(&url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .unwrap_or_else(|| url.clone())
            } else {
                label
            };
            mirrors.push(CuratedMirrorLink {
                label: display_label,
                url,
                retired: false,
                is_community,
            });
        }

        // Extract inline note after " - " outside markdown links.
        let note = trimmed.split_once(" - ").and_then(|(_, right)| {
            let without_links = strip_markdown_links(right);
            let cleaned = clean_display_text(&without_links.replace(['/', ',', '*'], " "));
            (!cleaned.is_empty()).then_some(cleaned)
        });

        entries.push(CuratedSiteEntry {
            id,
            source_id: CuratedSourceId::FmhyMangaStars,
            slug,
            name: primary_name,
            primary_url,
            icon_url: None,
            rank: Some(rank),
            is_new: false,
            is_starred: true,
            note,
            positives: Vec::new(),
            negatives: Vec::new(),
            mirrors,
        });
    }

    entries
}

fn strip_markdown_links(text: &str) -> String {
    let mut out = String::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(cb) = text[i + 1..].find(']')
            && text[i + 1 + cb + 1..].starts_with('(')
            && let Some(cp) = text[i + 1 + cb + 2..].find(')')
        {
            i = i + 1 + cb + 2 + cp + 1;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn parse_fmhy_manga_html(html: &str) -> Vec<CuratedSiteEntry> {
    let Some(heading_idx) = html.find("id=\"manga\"") else {
        return Vec::new();
    };
    let after_heading = &html[heading_idx..];
    let Some(ul_start) = after_heading.find("<ul>") else {
        return Vec::new();
    };
    let ul_body = &after_heading[ul_start + 4..];
    let ul_end = ul_body.find("</ul>").unwrap_or(ul_body.len());
    let ul_slice = &ul_body[..ul_end];

    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;
    let mut cursor = 0usize;

    while let Some(rel) = ul_slice[cursor..].find("<li class=\"starred\"") {
        let li_start = cursor + rel;
        let Some(li_end_rel) = ul_slice[li_start..].find("</li>") else {
            break;
        };
        let li_html = &ul_slice[li_start..li_start + li_end_rel];
        cursor = li_start + li_end_rel + 5;

        let mut anchors = Vec::new();
        let mut a_cur = 0usize;
        while let Some(a_rel) = li_html[a_cur..].find("<a ") {
            let a_start = a_cur + a_rel;
            let Some(gt) = li_html[a_start..].find('>') else {
                break;
            };
            let tag = &li_html[a_start..=a_start + gt];
            let inner_start = a_start + gt + 1;
            let Some(close) = li_html[inner_start..].find("</a>") else {
                break;
            };
            let inner = &li_html[inner_start..inner_start + close];
            a_cur = inner_start + close + 4;

            let Some(href) = extract_attr(tag, "href") else {
                continue;
            };
            if !(href.starts_with("http://") || href.starts_with("https://")) {
                continue;
            }
            let mut label = strip_html_tags(inner);
            if label.is_empty() {
                label = extract_attr(inner, "alt")
                    .or_else(|| {
                        Url::parse(&href)
                            .ok()
                            .and_then(|u| u.host_str().map(str::to_owned))
                    })
                    .unwrap_or_else(|| href.clone());
            }
            anchors.push((label, href));
        }

        let Some((primary_name, primary_url)) = anchors.first().cloned() else {
            continue;
        };
        if primary_name.is_empty() {
            continue;
        }
        let slug = slugify(&primary_name);
        let id = format!("{}:{slug}", CuratedSourceId::FmhyMangaStars.as_str());
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        rank += 1;

        let mut mirrors = Vec::new();
        let mut seen_urls = HashSet::new();
        seen_urls.insert(norm_url(&primary_url));
        for (label, url) in anchors.into_iter().skip(1) {
            if !seen_urls.insert(norm_url(&url)) {
                continue;
            }
            let is_mirror_page = label.eq_ignore_ascii_case("mirrors");
            let is_community = !is_mirror_page && is_community_or_index_link(&label, &url);
            mirrors.push(CuratedMirrorLink {
                label,
                url,
                retired: false,
                is_community,
            });
        }

        entries.push(CuratedSiteEntry {
            id,
            source_id: CuratedSourceId::FmhyMangaStars,
            slug,
            name: primary_name,
            primary_url,
            icon_url: None,
            rank: Some(rank),
            is_new: false,
            is_starred: true,
            note: None,
            positives: Vec::new(),
            negatives: Vec::new(),
            mirrors,
        });
    }

    entries
}

fn is_meta_site_index_line(raw: &str) -> bool {
    let lower = raw.to_lowercase();
    raw.contains('🌐')
        || lower.contains("list of raw manga sites")
        || lower.contains("list of manga sites")
}

fn extract_html_anchors(fragment: &str) -> Vec<(String, String, Option<String>)> {
    let mut anchors = Vec::new();
    let mut a_cur = 0usize;
    while let Some(a_rel) = fragment[a_cur..].find("<a ") {
        let a_start = a_cur + a_rel;
        let Some(gt) = fragment[a_start..].find('>') else {
            break;
        };
        let tag = &fragment[a_start..=a_start + gt];
        let inner_start = a_start + gt + 1;
        let Some(close) = fragment[inner_start..].find("</a>") else {
            break;
        };
        let inner = &fragment[inner_start..inner_start + close];
        a_cur = inner_start + close + 4;

        let Some(href) = extract_attr(tag, "href") else {
            continue;
        };
        let href = href.trim().to_owned();
        if !(href.starts_with("http://") || href.starts_with("https://")) {
            continue;
        }
        let tip = extract_attr(inner, "data-tip")
            .or_else(|| extract_attr(inner, "aria-label"))
            .or_else(|| extract_attr(inner, "alt"));
        let label = strip_html_tags(inner);
        anchors.push((label, href, tip));
    }
    anchors
}

fn unique_curated_slug_and_id(
    source_id: CuratedSourceId,
    primary_name: &str,
    primary_url: &str,
    seen_ids: &mut HashSet<String>,
) -> Option<(String, String)> {
    let base_slug = slugify(primary_name);
    let mut slug = base_slug.clone();
    let mut id = format!("{}:{slug}", source_id.as_str());
    if !seen_ids.insert(id.clone()) {
        let host = Url::parse(primary_url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_owned))
            .unwrap_or_else(|| primary_url.to_owned());
        slug = format!("{base_slug}_{}", slugify(&host));
        id = format!("{}:{slug}", source_id.as_str());
        if !seen_ids.insert(id.clone()) {
            return None;
        }
    }
    Some((slug, id))
}

/// Parses an FMHY markdown section matching `target_heading` (normalized after
/// stripping `#` markers and `▷`, case-insensitive).
pub fn parse_fmhy_section_markdown(
    markdown: &str,
    target_heading: &str,
    source_id: CuratedSourceId,
    starred_only: bool,
) -> Vec<CuratedSiteEntry> {
    let expected = clean_display_text(target_heading).to_lowercase();
    let mut in_section = false;
    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;

    for raw_line in markdown.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with('#') {
            let hashes = trimmed.chars().take_while(|c| *c == '#').count();
            if (1..=4).contains(&hashes) {
                let heading =
                    clean_display_text(&trimmed[hashes..].replace('▷', "")).to_lowercase();
                if heading == expected {
                    in_section = true;
                    continue;
                } else if in_section {
                    break;
                }
            }
        }
        if !in_section {
            continue;
        }
        if !(trimmed.starts_with('*') || trimmed.starts_with('-')) {
            continue;
        }
        if starred_only && !trimmed.contains('⭐') {
            continue;
        }
        if is_meta_site_index_line(trimmed) {
            continue;
        }

        let links = extract_markdown_links(trimmed);
        let Some((primary_name, primary_url)) = links.first().cloned() else {
            continue;
        };
        if primary_name.is_empty() {
            continue;
        }
        let Some((slug, id)) =
            unique_curated_slug_and_id(source_id, &primary_name, &primary_url, &mut seen_ids)
        else {
            continue;
        };
        rank += 1;

        let mut mirrors = Vec::new();
        let mut seen_urls = HashSet::new();
        seen_urls.insert(norm_url(&primary_url));
        for (label, url) in links.into_iter().skip(1) {
            if !seen_urls.insert(norm_url(&url)) {
                continue;
            }
            let is_mirror_page = label.eq_ignore_ascii_case("mirrors");
            let is_community = !is_mirror_page && is_community_or_index_link(&label, &url);
            let display_label = if label.is_empty() {
                Url::parse(&url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .unwrap_or_else(|| url.clone())
            } else {
                label
            };
            mirrors.push(CuratedMirrorLink {
                label: display_label,
                url,
                retired: false,
                is_community,
            });
        }

        let note = trimmed.split_once(" - ").and_then(|(_, right)| {
            let without_links = strip_markdown_links(right);
            let cleaned = clean_display_text(&without_links.replace(['/', ',', '*'], " "));
            (!cleaned.is_empty()).then_some(cleaned)
        });

        entries.push(CuratedSiteEntry {
            id,
            source_id,
            slug,
            name: primary_name,
            primary_url,
            icon_url: None,
            rank: Some(rank),
            is_new: false,
            is_starred: trimmed.contains('⭐'),
            note,
            positives: Vec::new(),
            negatives: Vec::new(),
            mirrors,
        });
    }

    entries
}

/// Fallback HTML parser for FMHY `non-english` sections (`#manga`, `#reading-読書`).
pub fn parse_fmhy_section_html(
    html: &str,
    heading_ids: &[&str],
    source_id: CuratedSourceId,
    starred_only: bool,
) -> Vec<CuratedSiteEntry> {
    let heading_idx = heading_ids.iter().find_map(|id| {
        let needle = format!("id=\"{id}\"");
        html.find(&needle)
    });
    let Some(heading_idx) = heading_idx else {
        return Vec::new();
    };
    let after_heading = &html[heading_idx..];
    // Stop before the next h1/h2/h3 heading.
    let next_heading = after_heading[1..]
        .find("<h1")
        .into_iter()
        .chain(after_heading[1..].find("<h2"))
        .chain(after_heading[1..].find("<h3"))
        .min()
        .map(|i| i + 1)
        .unwrap_or(after_heading.len());
    let section_slice = &after_heading[..next_heading];

    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;
    let mut cursor = 0usize;

    while let Some(rel) = section_slice[cursor..].find("<li") {
        let li_start = cursor + rel;
        let Some(gt) = section_slice[li_start..].find('>') else {
            break;
        };
        let open_tag = &section_slice[li_start..=li_start + gt];
        let Some(li_end_rel) = section_slice[li_start..].find("</li>") else {
            break;
        };
        let li_html = &section_slice[li_start + gt + 1..li_start + li_end_rel];
        cursor = li_start + li_end_rel + 5;

        let is_starred = open_tag.contains("starred");
        if starred_only && !is_starred {
            continue;
        }
        let plain_text = strip_html_tags(li_html);
        if is_meta_site_index_line(&plain_text) {
            continue;
        }
        let anchors = extract_html_anchors(li_html);
        let Some((mut primary_name, primary_url, _)) = anchors.first().cloned() else {
            continue;
        };
        if primary_name.is_empty() {
            primary_name = Url::parse(&primary_url)
                .ok()
                .and_then(|u| u.host_str().map(str::to_owned))
                .unwrap_or_else(|| primary_url.clone());
        }
        let Some((slug, id)) =
            unique_curated_slug_and_id(source_id, &primary_name, &primary_url, &mut seen_ids)
        else {
            continue;
        };
        rank += 1;

        let mut mirrors = Vec::new();
        let mut seen_urls = HashSet::new();
        seen_urls.insert(norm_url(&primary_url));
        for (label, url, tip) in anchors.into_iter().skip(1) {
            if !seen_urls.insert(norm_url(&url)) {
                continue;
            }
            let display_label = if !label.is_empty() {
                label
            } else {
                tip.unwrap_or_else(|| {
                    Url::parse(&url)
                        .ok()
                        .and_then(|u| u.host_str().map(str::to_owned))
                        .unwrap_or_else(|| url.clone())
                })
            };
            let is_mirror_page = display_label.eq_ignore_ascii_case("mirrors");
            let is_community = !is_mirror_page && is_community_or_index_link(&display_label, &url);
            mirrors.push(CuratedMirrorLink {
                label: display_label,
                url,
                retired: false,
                is_community,
            });
        }

        let note = plain_text.split_once(" - ").and_then(|(_, right)| {
            let cleaned = clean_display_text(right);
            (!cleaned.is_empty()).then_some(cleaned)
        });

        entries.push(CuratedSiteEntry {
            id,
            source_id,
            slug,
            name: primary_name,
            primary_url,
            icon_url: None,
            rank: Some(rank),
            is_new: false,
            is_starred,
            note,
            positives: Vec::new(),
            negatives: Vec::new(),
            mirrors,
        });
    }

    entries
}

/// Parses `https://clarasguide.valeena.workers.dev/Guides/rawmangaz/` HTML.
pub fn parse_claras_guide_rawmangaz_html(html: &str) -> Vec<CuratedSiteEntry> {
    let body = html
        .find("<main")
        .and_then(|i| html[i..].find('>').map(|gt| &html[i + gt + 1..]))
        .unwrap_or(html);
    let cutoff = body
        .find("id=\"credits\"")
        .or_else(|| body.to_lowercase().find("<h2 id=\"credits\""))
        .unwrap_or(body.len());
    let content = &body[..cutoff];

    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;
    let mut current_heading: Option<String> = None;
    let mut is_manga_zip_family = false;
    let mut cursor = 0usize;

    while cursor < content.len() {
        let next_h3 = content[cursor..].find("<h3");
        let next_ul = content[cursor..].find("<ul");
        match (next_h3, next_ul) {
            (Some(h3_rel), ul_opt) if ul_opt.is_none_or(|u| h3_rel < u) => {
                let h3_start = cursor + h3_rel;
                let Some(gt) = content[h3_start..].find('>') else {
                    break;
                };
                let open_tag = &content[h3_start..=h3_start + gt];
                let Some(close) = content[h3_start + gt + 1..].find("</h3>") else {
                    break;
                };
                let heading_text =
                    strip_html_tags(&content[h3_start + gt + 1..h3_start + gt + 1 + close]);
                is_manga_zip_family = open_tag.contains("manga-zip-family")
                    || heading_text.to_lowercase().contains("manga-zip");
                current_heading = (!heading_text.is_empty()).then_some(heading_text);
                cursor = h3_start + gt + 1 + close + 5;
            }
            (_, Some(ul_rel)) => {
                let ul_start = cursor + ul_rel;
                let Some(gt) = content[ul_start..].find('>') else {
                    break;
                };
                let Some(ul_close) = content[ul_start + gt + 1..].find("</ul>") else {
                    break;
                };
                let ul_body = &content[ul_start + gt + 1..ul_start + gt + 1 + ul_close];
                cursor = ul_start + gt + 1 + ul_close + 5;

                if is_manga_zip_family {
                    let mut family_links = Vec::new();
                    let mut seen_urls = HashSet::new();
                    for (label, url, _) in extract_html_anchors(ul_body) {
                        if !seen_urls.insert(norm_url(&url)) {
                            continue;
                        }
                        let name = if label.is_empty() {
                            Url::parse(&url)
                                .ok()
                                .and_then(|u| u.host_str().map(str::to_owned))
                                .unwrap_or_else(|| url.clone())
                        } else {
                            label
                        };
                        family_links.push((name, url));
                    }
                    if let Some((_, primary_url)) = family_links.first().cloned() {
                        let slug = "manga_zip".to_owned();
                        let id =
                            format!("{}:{slug}", CuratedSourceId::ClarasGuideRawMangaz.as_str());
                        if seen_ids.insert(id.clone()) {
                            rank += 1;
                            let mirrors = family_links
                                .into_iter()
                                .skip(1)
                                .map(|(label, url)| {
                                    let is_community = is_community_or_index_link(&label, &url);
                                    CuratedMirrorLink {
                                        label,
                                        url,
                                        retired: false,
                                        is_community,
                                    }
                                })
                                .collect();
                            entries.push(CuratedSiteEntry {
                                id,
                                source_id: CuratedSourceId::ClarasGuideRawMangaz,
                                slug,
                                name: "Manga-Zip".to_owned(),
                                primary_url,
                                icon_url: None,
                                rank: Some(rank),
                                is_new: false,
                                is_starred: false,
                                note: current_heading.clone(),
                                positives: Vec::new(),
                                negatives: Vec::new(),
                                mirrors,
                            });
                        }
                    }
                    continue;
                }

                let mut li_cur = 0usize;
                while let Some(li_rel) = ul_body[li_cur..].find("<li") {
                    let li_start = li_cur + li_rel;
                    let Some(li_gt) = ul_body[li_start..].find('>') else {
                        break;
                    };
                    let Some(li_close) = ul_body[li_start + li_gt + 1..].find("</li>") else {
                        break;
                    };
                    let li_body = &ul_body[li_start + li_gt + 1..li_start + li_gt + 1 + li_close];
                    li_cur = li_start + li_gt + 1 + li_close + 5;

                    let anchors = extract_html_anchors(li_body);
                    let Some((mut primary_name, primary_url, _)) = anchors.first().cloned() else {
                        continue;
                    };
                    if primary_name.is_empty() {
                        primary_name = Url::parse(&primary_url)
                            .ok()
                            .and_then(|u| u.host_str().map(str::to_owned))
                            .unwrap_or_else(|| primary_url.clone());
                    }
                    let Some((slug, id)) = unique_curated_slug_and_id(
                        CuratedSourceId::ClarasGuideRawMangaz,
                        &primary_name,
                        &primary_url,
                        &mut seen_ids,
                    ) else {
                        continue;
                    };
                    rank += 1;

                    let mut mirrors = Vec::new();
                    let mut seen_urls = HashSet::new();
                    seen_urls.insert(norm_url(&primary_url));
                    for (label, url, _) in anchors.into_iter().skip(1) {
                        if !seen_urls.insert(norm_url(&url)) {
                            continue;
                        }
                        let display = if label.is_empty() {
                            Url::parse(&url)
                                .ok()
                                .and_then(|u| u.host_str().map(str::to_owned))
                                .unwrap_or_else(|| url.clone())
                        } else {
                            label
                        };
                        let is_community = is_community_or_index_link(&display, &url);
                        mirrors.push(CuratedMirrorLink {
                            label: display,
                            url,
                            retired: false,
                            is_community,
                        });
                    }

                    entries.push(CuratedSiteEntry {
                        id,
                        source_id: CuratedSourceId::ClarasGuideRawMangaz,
                        slug,
                        name: primary_name,
                        primary_url,
                        icon_url: None,
                        rank: Some(rank),
                        is_new: false,
                        is_starred: false,
                        note: current_heading.clone(),
                        positives: Vec::new(),
                        negatives: Vec::new(),
                        mirrors,
                    });
                }
            }
            _ => break,
        }
    }

    entries
}

/// Parses `## Manga` from `wotakumoe/Wotaku` `src/content/websites.md` (`== Online`
/// and `== Legal` tabs, including `[:alt:](url)` and `==m:https://...==` mirrors).
pub fn parse_wotaku_manga_markdown(markdown: &str) -> Vec<CuratedSiteEntry> {
    let mut in_manga = false;
    let mut active_tab = String::new();
    let mut in_manhwa = false;
    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;

    for raw_line in markdown.lines() {
        let trimmed = raw_line.trim();
        if let Some(rest) = trimmed.strip_prefix("## ") {
            let heading = clean_display_text(rest).to_lowercase();
            if heading == "manga" {
                in_manga = true;
                active_tab.clear();
                in_manhwa = false;
                continue;
            } else if in_manga {
                break;
            }
        }
        if !in_manga {
            continue;
        }
        if let Some(tab) = trimmed.strip_prefix("== ") {
            active_tab = clean_display_text(tab).to_lowercase();
            in_manhwa = false;
            continue;
        }
        if trimmed.starts_with("<collapsible") {
            in_manhwa = trimmed.to_lowercase().contains("manhwa");
            continue;
        }
        if trimmed.starts_with("</collapsible>") {
            in_manhwa = false;
            continue;
        }
        if active_tab != "online" && active_tab != "legal" {
            continue;
        }
        if !trimmed.starts_with('|') || trimmed.contains("|---") || trimmed.contains("| :---") {
            continue;
        }

        let Some(site_cell) = trimmed
            .split('|')
            .map(str::trim)
            .find(|cell| !extract_markdown_links(cell).is_empty())
        else {
            continue;
        };

        let links = extract_markdown_links(site_cell);
        let Some((raw_name, primary_url)) = links.first().cloned() else {
            continue;
        };
        let primary_name = clean_display_text(&raw_name.replace("**", ""));
        if primary_name.is_empty() {
            continue;
        }
        let Some((slug, id)) = unique_curated_slug_and_id(
            CuratedSourceId::WotakuManga,
            &primary_name,
            &primary_url,
            &mut seen_ids,
        ) else {
            continue;
        };
        rank += 1;

        let mut mirrors = Vec::new();
        let mut seen_urls = HashSet::new();
        seen_urls.insert(norm_url(&primary_url));

        for (raw_label, url) in links.into_iter().skip(1) {
            if !seen_urls.insert(norm_url(&url)) {
                continue;
            }
            let label = if raw_label.is_empty() || raw_label == ":alt:" {
                "Alternative".to_owned()
            } else {
                raw_label
            };
            let is_community = is_community_or_index_link(&label, &url);
            mirrors.push(CuratedMirrorLink {
                label,
                url,
                retired: false,
                is_community,
            });
        }

        // Extract `==m:https://...==` inline mirror directives.
        let mut m_cur = 0usize;
        while let Some(rel) = site_cell[m_cur..].find("==m:") {
            let start = m_cur + rel + 4;
            let Some(end_rel) = site_cell[start..].find("==") else {
                break;
            };
            let url = site_cell[start..start + end_rel].trim().to_owned();
            m_cur = start + end_rel + 2;
            if (url.starts_with("http://") || url.starts_with("https://"))
                && seen_urls.insert(norm_url(&url))
            {
                let is_community = is_community_or_index_link("Mirror", &url);
                mirrors.push(CuratedMirrorLink {
                    label: "Mirror".to_owned(),
                    url,
                    retired: false,
                    is_community,
                });
            }
        }

        let note = if active_tab == "legal" {
            Some(if in_manhwa {
                "Legal · Manhwa/hua".to_owned()
            } else {
                "Legal".to_owned()
            })
        } else {
            None
        };

        entries.push(CuratedSiteEntry {
            id,
            source_id: CuratedSourceId::WotakuManga,
            slug,
            name: primary_name,
            primary_url,
            icon_url: None,
            rank: Some(rank),
            is_new: false,
            is_starred: false,
            note,
            positives: Vec::new(),
            negatives: Vec::new(),
            mirrors,
        });
    }

    entries
}

/// Fallback HTML parser for `https://wotaku.wiki/websites#manga`.
pub fn parse_wotaku_manga_html(html: &str) -> Vec<CuratedSiteEntry> {
    let Some(start) = html.find("id=\"manga\"") else {
        return Vec::new();
    };
    let after = &html[start..];
    let end = after[1..]
        .find("<h2 ")
        .map(|i| i + 1)
        .unwrap_or(after.len());
    let section = &after[..end];

    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;
    let mut cursor = 0usize;

    while let Some(rel) = section[cursor..].find("<tr") {
        let tr_start = cursor + rel;
        let Some(tr_end) = section[tr_start..].find("</tr>") else {
            break;
        };
        let row = &section[tr_start..tr_start + tr_end];
        cursor = tr_start + tr_end + 5;

        let Some(td_start) = row.find("<td") else {
            continue;
        };
        let Some(td_gt) = row[td_start..].find('>') else {
            continue;
        };
        let Some(td_end) = row[td_start + td_gt + 1..].find("</td>") else {
            continue;
        };
        let first_cell = &row[td_start + td_gt + 1..td_start + td_gt + 1 + td_end];

        let anchors = extract_html_anchors(first_cell);
        let Some((mut primary_name, primary_url, _)) = anchors.first().cloned() else {
            continue;
        };
        if primary_name.is_empty() {
            primary_name = Url::parse(&primary_url)
                .ok()
                .and_then(|u| u.host_str().map(str::to_owned))
                .unwrap_or_else(|| primary_url.clone());
        }
        let Some((slug, id)) = unique_curated_slug_and_id(
            CuratedSourceId::WotakuManga,
            &primary_name,
            &primary_url,
            &mut seen_ids,
        ) else {
            continue;
        };
        rank += 1;

        let mut mirrors = Vec::new();
        let mut seen_urls = HashSet::new();
        seen_urls.insert(norm_url(&primary_url));
        for (label, url, tip) in anchors.into_iter().skip(1) {
            if !seen_urls.insert(norm_url(&url)) {
                continue;
            }
            let display = if !label.is_empty() {
                label
            } else {
                tip.unwrap_or_else(|| "Alternative".to_owned())
            };
            let is_community = is_community_or_index_link(&display, &url);
            mirrors.push(CuratedMirrorLink {
                label: display,
                url,
                retired: false,
                is_community,
            });
        }

        entries.push(CuratedSiteEntry {
            id,
            source_id: CuratedSourceId::WotakuManga,
            slug,
            name: primary_name,
            primary_url,
            icon_url: None,
            rank: Some(rank),
            is_new: false,
            is_starred: false,
            note: None,
            positives: Vec::new(),
            negatives: Vec::new(),
            mirrors,
        });
    }

    entries
}

/// Parses `https://justindex.cc/section/manga` Next.js RSC payload and extracts
/// active (non-graveyard) manga entries with host and icon URLs.
pub fn parse_justindex_manga_html(html: &str) -> Vec<CuratedSiteEntry> {
    let mut payload = String::new();
    let needle = "self.__next_f.push([1,\"";
    let mut cur = 0usize;
    while let Some(rel) = html[cur..].find(needle) {
        let str_start = cur + rel + needle.len() - 1; // opening `"`
        let bytes = html.as_bytes();
        let mut i = str_start + 1;
        let mut escaped = false;
        while i < bytes.len() {
            let b = bytes[i];
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                break;
            }
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quoted = &html[str_start..=i];
        if let Ok(decoded) = serde_json::from_str::<String>(quoted) {
            payload.push_str(&decoded);
        }
        cur = i + 1;
    }
    let haystack = if payload.is_empty() {
        html
    } else {
        payload.as_str()
    };

    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut rank = 0u32;

    let key = "\"entries\":[{\"id\":";
    let mut pos = 0usize;
    while let Some(rel) = haystack[pos..].find(key) {
        let arr_start = pos + rel + "\"entries\":".len();
        let bytes = haystack.as_bytes();
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escaped = false;
        let mut arr_end = None;
        for (idx, &b) in bytes[arr_start..].iter().enumerate() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'[' => depth += 1,
                b']' => {
                    depth -= 1;
                    if depth == 0 {
                        arr_end = Some(arr_start + idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(arr_end) = arr_end else {
            break;
        };
        pos = arr_end + 1;

        let Ok(items) =
            serde_json::from_str::<Vec<serde_json::Value>>(&haystack[arr_start..=arr_end])
        else {
            continue;
        };
        for item in items {
            if !item.get("graveyard").is_none_or(serde_json::Value::is_null) {
                continue;
            }
            if let Some(cat) = item.get("category_slug").and_then(|v| v.as_str())
                && !cat.is_empty()
                && !cat.eq_ignore_ascii_case("manga")
            {
                continue;
            }
            let name = clean_display_text(item.get("name").and_then(|v| v.as_str()).unwrap_or(""));
            let raw_host = item
                .get("host")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if name.is_empty() || raw_host.is_empty() {
                continue;
            }
            let primary_url = if raw_host.starts_with("http://") || raw_host.starts_with("https://")
            {
                raw_host.to_owned()
            } else {
                format!("https://{raw_host}")
            };
            let raw_slug = item
                .get("slug")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let slug = slugify(if raw_slug.is_empty() { &name } else { raw_slug });
            let id = format!("{}:{slug}", CuratedSourceId::JustIndexManga.as_str());
            if !seen_ids.insert(id.clone()) {
                continue;
            }
            rank += 1;
            let stamp = item
                .get("stamp")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let icon_url = (!raw_slug.is_empty()).then(|| {
                if stamp.is_empty() {
                    format!("https://justindex.cc/api/icon/{raw_slug}")
                } else {
                    format!("https://justindex.cc/api/icon/{raw_slug}?v={stamp}")
                }
            });
            let note = item
                .get("official")
                .and_then(|v| v.as_bool())
                .filter(|&b| b)
                .map(|_| "Official".to_owned());

            entries.push(CuratedSiteEntry {
                id,
                source_id: CuratedSourceId::JustIndexManga,
                slug,
                name,
                primary_url,
                icon_url,
                rank: Some(rank),
                is_new: false,
                is_starred: false,
                note,
                positives: Vec::new(),
                negatives: Vec::new(),
                mirrors: Vec::new(),
            });
        }
    }

    entries
}

// --- Mihon index.pb / index.min.json decoding ---

fn read_varint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < bytes.len() && shift < 64 {
        let b = bytes[*pos];
        *pos += 1;
        result |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

enum PbField<'a> {
    Varint,
    Bytes(&'a [u8]),
}

fn parse_pb_message(bytes: &[u8]) -> HashMap<u32, Vec<PbField<'_>>> {
    let mut map: HashMap<u32, Vec<PbField<'_>>> = HashMap::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let Some(key) = read_varint(bytes, &mut pos) else {
            break;
        };
        let wire_type = (key & 0x7) as u8;
        let field_num = (key >> 3) as u32;
        match wire_type {
            0 => {
                let Some(_) = read_varint(bytes, &mut pos) else {
                    break;
                };
                map.entry(field_num).or_default().push(PbField::Varint);
            }
            1 => {
                if pos + 8 > bytes.len() {
                    break;
                }
                pos += 8;
            }
            2 => {
                let Some(len) = read_varint(bytes, &mut pos) else {
                    break;
                };
                let len = len as usize;
                if pos.saturating_add(len) > bytes.len() {
                    break;
                }
                let slice = &bytes[pos..pos + len];
                pos += len;
                map.entry(field_num)
                    .or_default()
                    .push(PbField::Bytes(slice));
            }
            5 => {
                if pos + 4 > bytes.len() {
                    break;
                }
                pos += 4;
            }
            _ => break,
        }
    }
    map
}

fn pb_first_str(fields: Option<&Vec<PbField<'_>>>) -> String {
    fields
        .and_then(|list| list.first())
        .and_then(|f| match f {
            PbField::Bytes(b) => std::str::from_utf8(b).ok().map(str::to_owned),
            PbField::Varint => None,
        })
        .unwrap_or_default()
}

fn decode_mihon_repo_bytes(raw_bytes: &[u8], repo_url: &str) -> Vec<RepoExtensionInfo> {
    let mut decompressed = Vec::new();
    let bytes: &[u8] = if raw_bytes.len() >= 2 && raw_bytes[0] == 0x1F && raw_bytes[1] == 0x8B {
        let mut decoder = GzDecoder::new(raw_bytes);
        if decoder.read_to_end(&mut decompressed).is_ok() {
            &decompressed
        } else {
            raw_bytes
        }
    } else {
        raw_bytes
    };

    let base_repo_url = repo_url
        .trim_end_matches("/index.min.json")
        .trim_end_matches("/index.json")
        .trim_end_matches("/index.pb.gz")
        .trim_end_matches("/index.pb")
        .trim_end_matches('/');

    // JSON index format (`index.min.json` / `index.json`).
    if bytes.first().is_some_and(|b| *b == b'{' || *b == b'[') {
        let Ok(val) = serde_json::from_slice::<serde_json::Value>(bytes) else {
            return Vec::new();
        };
        let list = if let Some(arr) = val.as_array() {
            arr.as_slice()
        } else if let Some(arr) = val
            .get("extensionList")
            .and_then(|e| e.get("extensions"))
            .and_then(|e| e.as_array())
        {
            arr.as_slice()
        } else {
            return Vec::new();
        };

        let mut out = Vec::new();
        for item in list {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let pkg = obj
                .get("pkg")
                .or_else(|| obj.get("packageName"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            let raw_name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if pkg.is_empty() && raw_name.is_empty() {
                continue;
            }
            if raw_name.starts_with("Aniyomi: ") || raw_name.starts_with("AniZen: ") {
                continue;
            }
            let name = raw_name
                .strip_prefix("Tachiyomi: ")
                .or_else(|| raw_name.strip_prefix("Mihon: "))
                .unwrap_or(raw_name)
                .trim()
                .to_owned();
            let version = obj
                .get("version")
                .or_else(|| obj.get("versionName"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_owned();
            let mut base_urls = Vec::new();
            let mut lang = obj
                .get("lang")
                .and_then(|v| v.as_str())
                .unwrap_or("all")
                .to_owned();
            if let Some(sources) = obj.get("sources").and_then(|v| v.as_array()) {
                for src in sources {
                    if let Some(u) = src
                        .get("baseUrl")
                        .or_else(|| src.get("homeUrl"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        base_urls.push(u.to_owned());
                    }
                    if lang == "all"
                        && let Some(l) = src
                            .get("lang")
                            .or_else(|| src.get("language"))
                            .and_then(|v| v.as_str())
                    {
                        lang = l.to_owned();
                    }
                }
            }
            let icon_url = obj
                .get("resources")
                .and_then(|r| r.get("iconUrl"))
                .and_then(|v| v.as_str())
                .map(|s| {
                    if s.starts_with("http") {
                        s.to_owned()
                    } else {
                        format!("{base_repo_url}/{}", s.trim_start_matches('/'))
                    }
                })
                .or_else(|| (!pkg.is_empty()).then(|| format!("{base_repo_url}/icon/{pkg}.png")));
            out.push(RepoExtensionInfo {
                pkg,
                name,
                lang,
                version,
                icon_url,
                repo_url: repo_url.to_owned(),
                base_urls,
            });
        }
        return out;
    }

    // Protobuf index format (`index.pb`).
    let root = parse_pb_message(bytes);
    let ext_blobs: Vec<&[u8]> =
        if let Some(PbField::Bytes(ext_list_bytes)) = root.get(&101).and_then(|v| v.first()) {
            let ext_list = parse_pb_message(ext_list_bytes);
            ext_list
                .get(&1)
                .map(|fields| {
                    fields
                        .iter()
                        .filter_map(|f| match f {
                            PbField::Bytes(b) => Some(*b),
                            PbField::Varint => None,
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            root.get(&1)
                .map(|fields| {
                    fields
                        .iter()
                        .filter_map(|f| match f {
                            PbField::Bytes(b) => Some(*b),
                            PbField::Varint => None,
                        })
                        .collect()
                })
                .unwrap_or_default()
        };

    let mut out = Vec::with_capacity(ext_blobs.len());
    for blob in ext_blobs {
        let em = parse_pb_message(blob);
        let raw_name = pb_first_str(em.get(&1));
        let pkg = pb_first_str(em.get(&2));
        if pkg.is_empty() && raw_name.is_empty() {
            continue;
        }
        if raw_name.starts_with("Aniyomi: ") || raw_name.starts_with("AniZen: ") {
            continue;
        }
        let name = raw_name
            .strip_prefix("Tachiyomi: ")
            .or_else(|| raw_name.strip_prefix("Mihon: "))
            .unwrap_or(&raw_name)
            .trim()
            .to_owned();
        let version = pb_first_str(em.get(&6));
        let mut icon_url = None;
        if let Some(PbField::Bytes(res_bytes)) = em.get(&3).and_then(|v| v.first()) {
            let rm = parse_pb_message(res_bytes);
            let raw_icon = pb_first_str(rm.get(&2));
            if !raw_icon.is_empty() {
                icon_url = Some(if raw_icon.starts_with("http") {
                    raw_icon
                } else {
                    format!("{base_repo_url}/{}", raw_icon.trim_start_matches('/'))
                });
            }
        }
        if icon_url.is_none() && !pkg.is_empty() {
            icon_url = Some(format!("{base_repo_url}/icon/{pkg}.png"));
        }

        let mut lang = String::from("all");
        let mut base_urls = Vec::new();
        if let Some(src_fields) = em.get(&8) {
            for sf in src_fields {
                if let PbField::Bytes(sb) = sf {
                    let sm = parse_pb_message(sb);
                    let src_lang = pb_first_str(sm.get(&3));
                    if lang == "all" && !src_lang.is_empty() {
                        lang = src_lang;
                    }
                    let home = pb_first_str(sm.get(&4));
                    if !home.is_empty() {
                        base_urls.push(home);
                    }
                }
            }
        }

        out.push(RepoExtensionInfo {
            pkg,
            name,
            lang,
            version,
            icon_url,
            repo_url: repo_url.to_owned(),
            base_urls,
        });
    }

    out
}

fn anymex_root_dir() -> Option<PathBuf> {
    let docs = dirs::document_dir().or_else(|| dirs::home_dir().map(|h| h.join("Documents")))?;
    let dir = docs.join("AnymeX");
    dir.is_dir().then_some(dir)
}

pub fn anymex_extensions_dir() -> Option<PathBuf> {
    let root = anymex_root_dir()?;
    let dir = root.join("Extensions").join("Aniyomi");
    dir.is_dir().then_some(dir)
}

fn normalize_mihon_repo_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Ok(parsed) = Url::parse(trimmed) else {
        return trimmed.to_owned();
    };
    if parsed
        .host_str()
        .is_some_and(|h| h.eq_ignore_ascii_case("github.com"))
    {
        let segs: Vec<&str> = parsed
            .path_segments()
            .map(|it| it.filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        if segs.len() >= 4 && (segs[2] == "raw" || segs[2] == "blob") {
            let owner = segs[0];
            let repo = segs[1];
            let rest = segs[3..].join("/");
            return format!("https://raw.githubusercontent.com/{owner}/{repo}/{rest}");
        }
        if segs.len() == 2 {
            let owner = segs[0];
            let repo = segs[1].strip_suffix(".git").unwrap_or(segs[1]);
            return format!("https://raw.githubusercontent.com/{owner}/{repo}/main/index.min.json");
        }
    }
    trimmed.to_owned()
}

fn load_anymex_configured_mihon_repos(root_dir: &Path) -> Vec<String> {
    let path = root_dir.join(ANYMEX_CONFIGURED_REPOS_FILE);
    let Ok(raw) = fs_err::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    let arr = val
        .as_array()
        .or_else(|| val.get("repos").and_then(|v| v.as_array()));
    let Some(items) = arr else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in items {
        let Some(url_str) = item.as_str() else {
            continue;
        };
        let normalized = normalize_mihon_repo_url(url_str);
        let key = normalized.trim_end_matches('/').to_lowercase();
        if !key.is_empty() && seen.insert(key) {
            out.push(normalized);
        }
    }
    out
}

fn is_anymex_extensions_watch_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_lowercase();
    lower.ends_with(".jar") || lower == ANYMEX_CONFIGURED_REPOS_FILE
}

/// Watches Better AnymeX's local Mihon extensions directory (and configured repo
/// list) so Koharu's Extension Checker refreshes automatically as soon as
/// Better AnymeX finishes installing, updating, or uninstalling an extension.
pub fn watch_anymex_extensions(
    on_change: impl Fn() + Send + Sync + 'static,
) -> Result<Option<notify::RecommendedWatcher>> {
    use notify::{EventKind, RecursiveMode, Watcher as _};

    let ext_dir = anymex_extensions_dir();
    let root_dir = anymex_root_dir();
    if ext_dir.is_none() && root_dir.is_none() {
        return Ok(None);
    }

    let watched_ext = ext_dir.clone();
    let mut watcher = notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
        let Ok(event) = event else {
            return;
        };
        if matches!(event.kind, EventKind::Access(_)) {
            return;
        }
        let relevant = event.need_rescan()
            || event.paths.is_empty()
            || event.paths.iter().any(|p| {
                watched_ext.as_deref().is_some_and(|dir| p == dir)
                    || is_anymex_extensions_watch_path(p)
            });
        if relevant {
            on_change();
        }
    })?;

    if let Some(dir) = &ext_dir {
        watcher.watch(dir, RecursiveMode::NonRecursive)?;
    }
    if let Some(root) = &root_dir {
        let _ = watcher.watch(root, RecursiveMode::NonRecursive);
    }

    Ok(Some(watcher))
}

fn scan_installed_anymex_jars(ext_dir: &Path) -> Vec<InstalledJarInfo> {
    let Ok(entries) = fs_err::read_dir(ext_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if !ext.eq_ignore_ascii_case("jar") {
            continue;
        }
        if let Some(info) = read_jar_metadata(&path) {
            out.push(info);
        }
    }
    out
}

fn read_jar_metadata(jar_path: &Path) -> Option<InstalledJarInfo> {
    let file = std::fs::File::open(jar_path).ok()?;
    let mut archive = zip::ZipArchive::new(file).ok()?;

    let mut json_text = None;
    for meta_name in [
        "META-INF/anymex-extension.json",
        "META-INF/miwayomi-extension.json",
    ] {
        if let Ok(mut entry) = archive.by_name(meta_name) {
            let mut buf = String::new();
            if entry.read_to_string(&mut buf).is_ok() && !buf.trim().is_empty() {
                json_text = Some(buf);
                break;
            }
        }
    }

    let file_stem = jar_path.file_stem()?.to_string_lossy().into_owned();
    let Some(raw) = json_text else {
        let lang = infer_lang_from_pkg(&file_stem);
        return Some(InstalledJarInfo {
            pkg: file_stem.clone(),
            name: file_stem
                .rsplit('.')
                .next()
                .unwrap_or(&file_stem)
                .to_owned(),
            lang,
            version: String::new(),
            jar_path: jar_path.to_path_buf(),
        });
    };

    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    if val.get("isAnime").and_then(|v| v.as_bool()) == Some(true) {
        return None;
    }
    let pkg = val
        .get("pkgName")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&file_stem)
        .to_owned();
    let name = val
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| pkg.rsplit('.').next().unwrap_or(&pkg))
        .to_owned();
    let version = val
        .get("versionName")
        .or_else(|| val.get("version"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_owned();
    let lang = infer_lang_from_pkg(&pkg);

    Some(InstalledJarInfo {
        pkg,
        name,
        lang,
        version,
        jar_path: jar_path.to_path_buf(),
    })
}

fn infer_lang_from_pkg(pkg: &str) -> String {
    let parts: Vec<&str> = pkg.split('.').collect();
    if parts.len() >= 2 {
        let candidate = parts[parts.len() - 2];
        if candidate.len() <= 5 && candidate.chars().all(|c| c.is_ascii_alphabetic()) {
            return candidate.to_lowercase();
        }
    }
    "all".to_owned()
}

fn match_priority(via: &str) -> u8 {
    if via == "koharu-builtin" {
        0
    } else if via == "primary" {
        1
    } else if via.starts_with("mirror:") {
        2
    } else if via.starts_with("retired-mirror:") {
        3
    } else if via == "name" {
        4
    } else {
        5
    }
}

fn candidate_matches_host(candidate: &PoolEntry, target: &ParsedHostInfo) -> bool {
    if let Some(suffix) = &candidate.pkg_suffix
        && suffix.len() >= 4
        && !GENERIC_STEMS.contains(&suffix.as_str())
    {
        if let Some(sub) = &target.meaningful_subdomain {
            let c1 = normalize_identifier(&format!("{sub}{}", target.sld));
            let c2 = normalize_identifier(&format!("{}{sub}", target.sld));
            if *suffix == c1 || *suffix == c2 {
                return true;
            }
        } else if *suffix == target.sld
            || target
                .rotating_stem
                .as_deref()
                .is_some_and(|stem| stem == suffix.as_str())
        {
            return true;
        }
    }

    for ext_host in &candidate.hosts {
        if ext_host.full_host == target.full_host
            || ext_host.normalized_host == target.normalized_host
        {
            return true;
        }
        if target.meaningful_subdomain.is_some() {
            if ext_host.meaningful_subdomain == target.meaningful_subdomain
                && ext_host.sld == target.sld
                && !GENERIC_STEMS.contains(&target.sld.as_str())
            {
                return true;
            }
            continue;
        }
        if ext_host.registrable_domain == target.registrable_domain {
            return true;
        }
        if target.sld.len() >= 4
            && !target.sld.starts_with("xn--")
            && !GENERIC_STEMS.contains(&target.sld.as_str())
            && ext_host.sld == target.sld
        {
            return true;
        }
        let target_stem = target.rotating_stem.as_deref().or_else(|| {
            (target.sld.len() >= 4 && !GENERIC_STEMS.contains(&target.sld.as_str()))
                .then_some(target.sld.as_str())
        });
        let ext_stem = ext_host.rotating_stem.as_deref().or_else(|| {
            (ext_host.sld.len() >= 4 && !GENERIC_STEMS.contains(&ext_host.sld.as_str()))
                .then_some(ext_host.sld.as_str())
        });
        if let (Some(ts), Some(es)) = (target_stem, ext_stem)
            && ts == es
            && (target.rotating_stem.is_some() || ext_host.rotating_stem.is_some())
        {
            return true;
        }
    }
    false
}

fn candidate_matches_name_tokens(candidate: &PoolEntry, tokens: &[String]) -> bool {
    for token in tokens {
        if token.len() < 4 || GENERIC_STEMS.contains(&token.as_str()) {
            continue;
        }
        if candidate.normalized_name == *token {
            return true;
        }
        if candidate
            .pkg_suffix
            .as_deref()
            .is_some_and(|s| s == token.as_str())
        {
            return true;
        }
    }
    false
}

fn is_local_only_extension(entry: &PoolEntry) -> bool {
    entry
        .pkg_suffix
        .as_deref()
        .is_some_and(|s| KNOWN_LOCAL_ONLY_SUFFIXES.contains(&s))
}

fn load_history_file(data_dir: &Path) -> Vec<CheckerHistorySnapshot> {
    let path = data_dir.join(HISTORY_FILE_NAME);
    let Ok(raw) = fs_err::read_to_string(&path) else {
        return Vec::new();
    };
    serde_json::from_str::<HistoryFilePayload>(&raw)
        .map(|p| p.snapshots)
        .unwrap_or_default()
}

fn save_history_file(data_dir: &Path, snapshots: &[CheckerHistorySnapshot]) -> Result<()> {
    fs_err::create_dir_all(data_dir)?;
    let path = data_dir.join(HISTORY_FILE_NAME);
    let trimmed: Vec<CheckerHistorySnapshot> = snapshots
        .iter()
        .take(MAX_SNAPSHOTS)
        .enumerate()
        .map(|(i, snap)| {
            let mut copy = snap.clone();
            if i > 0 {
                copy.sites.clear();
                copy.extensions.clear();
            }
            copy
        })
        .collect();
    let payload = HistoryFilePayload {
        version: 1,
        updated_at: now_iso_utc(),
        snapshots: trimmed,
    };
    let tmp = data_dir.join(format!("{HISTORY_FILE_NAME}.tmp"));
    fs_err::write(&tmp, serde_json::to_string_pretty(&payload)?)?;
    fs_err::rename(&tmp, &path)?;
    Ok(())
}

pub fn get_cached_history(data_dir: &Path) -> Vec<CheckerHistorySnapshot> {
    load_history_file(data_dir)
}

async fn fetch_curated_lists(
    client: &reqwest::Client,
) -> (Vec<CuratedSiteEntry>, Vec<SourceErrorItem>) {
    let mut errors = Vec::new();

    let main_json_fut = async {
        match client
            .get("https://everythingmoe.com/data/cache/main.json")
            .send()
            .await
            .and_then(|r| r.error_for_status())
        {
            Ok(resp) => resp
                .json::<serde_json::Value>()
                .await
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default(),
            Err(_) => serde_json::Map::new(),
        }
    };
    let em_manga_fut = async {
        client
            .get("https://everythingmoe.com/section/manga?filter=Raws")
            .send()
            .await
            .and_then(|r| r.error_for_status())
            .map_err(anyhow::Error::from)?
            .text()
            .await
            .map_err(anyhow::Error::from)
    };
    let em_manhwa_fut = async {
        client
            .get("https://everythingmoe.com/section/manhwa?filter=Raws")
            .send()
            .await
            .and_then(|r| r.error_for_status())
            .map_err(anyhow::Error::from)?
            .text()
            .await
            .map_err(anyhow::Error::from)
    };
    let fmhy_fut = async {
        let md_res = client
            .get("https://raw.githubusercontent.com/fmhy/edit/main/docs/reading.md")
            .send()
            .await
            .and_then(|r| r.error_for_status());
        if let Ok(resp) = md_res
            && let Ok(text) = resp.text().await
        {
            let parsed = parse_fmhy_manga_markdown(&text);
            if !parsed.is_empty() {
                return Ok::<Vec<CuratedSiteEntry>, anyhow::Error>(parsed);
            }
        }
        let html = client
            .get("https://fmhy.pages.dev/reading")
            .send()
            .await
            .and_then(|r| r.error_for_status())?
            .text()
            .await?;
        let parsed = parse_fmhy_manga_html(&html);
        if parsed.is_empty() {
            bail!("No starred entries parsed from FMHY #manga");
        }
        Ok(parsed)
    };

    let fmhy_non_english_fut = async {
        let mut zh_entries = Vec::new();
        let mut jp_entries = Vec::new();
        let mut md_err: Option<String> = None;
        match client
            .get("https://raw.githubusercontent.com/fmhy/edit/main/docs/non-english.md")
            .send()
            .await
            .and_then(|r| r.error_for_status())
        {
            Ok(resp) => match resp.text().await {
                Ok(text) => {
                    zh_entries = parse_fmhy_section_markdown(
                        &text,
                        "Manga",
                        CuratedSourceId::FmhyNonEnglishManga,
                        false,
                    );
                    jp_entries = parse_fmhy_section_markdown(
                        &text,
                        "Reading / 読書",
                        CuratedSourceId::FmhyNonEnglishJapaneseReading,
                        false,
                    );
                }
                Err(e) => md_err = Some(e.to_string()),
            },
            Err(e) => md_err = Some(e.to_string()),
        }

        if zh_entries.is_empty() || jp_entries.is_empty() {
            match client
                .get("https://fmhy.pages.dev/non-english")
                .send()
                .await
                .and_then(|r| r.error_for_status())
            {
                Ok(resp) => {
                    if let Ok(html) = resp.text().await {
                        if zh_entries.is_empty() {
                            zh_entries = parse_fmhy_section_html(
                                &html,
                                &["manga"],
                                CuratedSourceId::FmhyNonEnglishManga,
                                false,
                            );
                        }
                        if jp_entries.is_empty() {
                            jp_entries = parse_fmhy_section_html(
                                &html,
                                &["reading-読書", "reading-%E8%AA%AD%E6%9B%B8"],
                                CuratedSourceId::FmhyNonEnglishJapaneseReading,
                                false,
                            );
                        }
                    }
                }
                Err(e) => {
                    let msg = match md_err {
                        Some(m) => format!("Markdown: {m} | HTML: {e}"),
                        None => e.to_string(),
                    };
                    let zh_res = if zh_entries.is_empty() {
                        Err(anyhow!("{msg}"))
                    } else {
                        Ok(zh_entries)
                    };
                    let jp_res = if jp_entries.is_empty() {
                        Err(anyhow!("{msg}"))
                    } else {
                        Ok(jp_entries)
                    };
                    return (zh_res, jp_res);
                }
            }
        }

        let zh_res = if zh_entries.is_empty() {
            Err(anyhow!("No entries parsed from FMHY non-english #manga"))
        } else {
            Ok(zh_entries)
        };
        let jp_res = if jp_entries.is_empty() {
            Err(anyhow!(
                "No entries parsed from FMHY non-english #reading-読書"
            ))
        } else {
            Ok(jp_entries)
        };
        (zh_res, jp_res)
    };

    let claras_fut = async {
        let html = client
            .get("https://clarasguide.valeena.workers.dev/Guides/rawmangaz/")
            .send()
            .await
            .and_then(|r| r.error_for_status())?
            .text()
            .await?;
        let parsed = parse_claras_guide_rawmangaz_html(&html);
        if parsed.is_empty() {
            bail!("No entries parsed from Clara's Guide rawmangaz");
        }
        Ok::<Vec<CuratedSiteEntry>, anyhow::Error>(parsed)
    };

    let wotaku_fut = async {
        if let Ok(resp) = client
            .get("https://raw.githubusercontent.com/wotakumoe/Wotaku/main/src/content/websites.md")
            .send()
            .await
            .and_then(|r| r.error_for_status())
            && let Ok(text) = resp.text().await
        {
            let parsed = parse_wotaku_manga_markdown(&text);
            if !parsed.is_empty() {
                return Ok::<Vec<CuratedSiteEntry>, anyhow::Error>(parsed);
            }
        }
        let html = client
            .get("https://wotaku.wiki/websites")
            .send()
            .await
            .and_then(|r| r.error_for_status())?
            .text()
            .await?;
        let parsed = parse_wotaku_manga_html(&html);
        if parsed.is_empty() {
            bail!("No entries parsed from Wotaku #manga");
        }
        Ok(parsed)
    };

    let justindex_fut = async {
        let html = client
            .get("https://justindex.cc/section/manga")
            .send()
            .await
            .and_then(|r| r.error_for_status())?
            .text()
            .await?;
        let parsed = parse_justindex_manga_html(&html);
        if parsed.is_empty() {
            bail!("No entries parsed from JustIndex /section/manga");
        }
        Ok::<Vec<CuratedSiteEntry>, anyhow::Error>(parsed)
    };

    let (main_json, em_manga, em_manhwa, fmhy, (fmhy_zh, fmhy_jp), claras, wotaku, justindex) = tokio::join!(
        main_json_fut,
        em_manga_fut,
        em_manhwa_fut,
        fmhy_fut,
        fmhy_non_english_fut,
        claras_fut,
        wotaku_fut,
        justindex_fut
    );

    let mut entries = Vec::new();
    match em_manga {
        Ok(html) => entries.extend(parse_everythingmoe_section(
            &html,
            &main_json,
            CuratedSourceId::EverythingMoeMangaRaws,
            "Raws",
        )),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::EverythingMoeMangaRaws,
            message: e.to_string(),
        }),
    }
    match em_manhwa {
        Ok(html) => entries.extend(parse_everythingmoe_section(
            &html,
            &main_json,
            CuratedSourceId::EverythingMoeManhwaRaws,
            "Raws",
        )),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::EverythingMoeManhwaRaws,
            message: e.to_string(),
        }),
    }
    match fmhy {
        Ok(list) => entries.extend(list),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::FmhyMangaStars,
            message: e.to_string(),
        }),
    }
    match fmhy_zh {
        Ok(list) => entries.extend(list),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::FmhyNonEnglishManga,
            message: e.to_string(),
        }),
    }
    match fmhy_jp {
        Ok(list) => entries.extend(list),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::FmhyNonEnglishJapaneseReading,
            message: e.to_string(),
        }),
    }
    match claras {
        Ok(list) => entries.extend(list),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::ClarasGuideRawMangaz,
            message: e.to_string(),
        }),
    }
    match wotaku {
        Ok(list) => entries.extend(list),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::WotakuManga,
            message: e.to_string(),
        }),
    }
    match justindex {
        Ok(list) => entries.extend(list),
        Err(e) => errors.push(SourceErrorItem {
            source_id: CuratedSourceId::JustIndexManga,
            message: e.to_string(),
        }),
    }

    (entries, errors)
}

async fn fetch_all_mihon_repos(client: &reqwest::Client) -> Vec<RepoExtensionInfo> {
    let configured = anymex_root_dir()
        .map(|root| load_anymex_configured_mihon_repos(&root))
        .unwrap_or_default();
    let repo_urls: Vec<String> = if !configured.is_empty() {
        configured
    } else {
        DEFAULT_MIHON_REPOS
            .iter()
            .map(|(_, url)| (*url).to_owned())
            .collect()
    };

    let futs = repo_urls.into_iter().map(|url| {
        let client = client.clone();
        async move {
            let Ok(resp) = client.get(&url).send().await else {
                return Vec::new();
            };
            if !resp.status().is_success() {
                return Vec::new();
            }
            let Ok(bytes) = resp.bytes().await else {
                return Vec::new();
            };
            decode_mihon_repo_bytes(&bytes, &url)
        }
    });
    join_all(futs).await.into_iter().flatten().collect()
}

async fn fetch_github_commits(
    client: &reqwest::Client,
    repo_slug: &str,
    label: &str,
    path_filter: Option<&str>,
    is_fmhy: bool,
    is_koharu_extensions: bool,
) -> Vec<ExtensionUpstreamCommit> {
    let mut url = format!("https://api.github.com/repos/{repo_slug}/commits?per_page=10");
    if let Some(p) = path_filter {
        url.push_str(&format!("&path={p}"));
    }
    let Ok(resp) = client
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
    else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(items) = resp.json::<Vec<serde_json::Value>>().await else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let Some(sha) = item.get("sha").and_then(|v| v.as_str()) else {
            continue;
        };
        let short_sha = sha.chars().take(7).collect::<String>();
        let commit = item.get("commit");
        let message = commit
            .and_then(|c| c.get("message"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("")
            .to_owned();
        let author = commit
            .and_then(|c| c.get("author"))
            .and_then(|a| a.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let date = commit
            .and_then(|c| c.get("author"))
            .and_then(|a| a.get("date"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let html_url = item
            .get("html_url")
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("https://github.com/{repo_slug}/commit/{sha}"));
        out.push(ExtensionUpstreamCommit {
            repo_slug: repo_slug.to_owned(),
            label: label.to_owned(),
            sha: sha.to_owned(),
            short_sha,
            message,
            author,
            date,
            html_url,
            is_fmhy,
            is_koharu_extensions,
        });
    }
    out
}

pub async fn fetch_all_upstream_commits() -> Result<Vec<ExtensionUpstreamCommit>> {
    let client = github_client()?;
    let targets: &[(&str, &str, Option<&str>, bool, bool)] = &[
        (
            "koharu-rs/extensions",
            "Koharu Built-in Extensions",
            None,
            false,
            true,
        ),
        (
            "fmhy/edit",
            "FMHY Reading (#Manga)",
            Some("docs/reading.md"),
            true,
            false,
        ),
        (
            "fmhy/edit",
            "FMHY Non-English (Manga & 読書)",
            Some("docs/non-english.md"),
            true,
            false,
        ),
        (
            "wotakumoe/Wotaku",
            "Wotaku Wiki (Websites)",
            Some("src/content/websites.md"),
            false,
            false,
        ),
        (
            "keiyoushi/extensions",
            "keiyoushi/extensions",
            None,
            false,
            false,
        ),
        (
            "mojuru/cursed-manga-repo",
            "mojuru/cursed-manga-repo",
            None,
            false,
            false,
        ),
        (
            "FelipeGFA/extensoes",
            "FelipeGFA/extensoes",
            None,
            false,
            false,
        ),
        (
            "itsme-arty/its-me-extensions-repo",
            "itsme-arty/its-me-extensions-repo",
            None,
            false,
            false,
        ),
    ];
    let futs = targets
        .iter()
        .map(|(slug, label, path, is_fmhy, is_koharu)| {
            fetch_github_commits(&client, slug, label, *path, *is_fmhy, *is_koharu)
        });
    let mut combined: Vec<ExtensionUpstreamCommit> =
        join_all(futs).await.into_iter().flatten().collect();
    combined.sort_by(|a, b| b.date.cmp(&a.date));
    Ok(combined)
}

pub async fn fetch_fmhy_commit_manga_diff(sha: &str) -> Result<String> {
    let clean_sha = sha.trim();
    if clean_sha.is_empty() || !clean_sha.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("invalid commit SHA");
    }
    let client = github_client()?;
    let url = format!("https://api.github.com/repos/fmhy/edit/commits/{clean_sha}");
    let resp = client
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?
        .error_for_status()?;
    let json: serde_json::Value = resp.json().await?;
    let files = json
        .get("files")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    for file in files {
        let filename = file.get("filename").and_then(|v| v.as_str()).unwrap_or("");
        if filename == "docs/reading.md" || filename == "docs/non-english.md" {
            let patch = file.get("patch").and_then(|v| v.as_str()).unwrap_or("");
            return Ok(extract_manga_lines_from_patch(patch));
        }
    }
    Ok("No diff lines found for FMHY reading/non-english docs in this commit.".to_owned())
}

fn extract_manga_lines_from_patch(patch: &str) -> String {
    if patch.trim().is_empty() {
        return "Empty diff patch.".to_owned();
    }
    let mut interesting = Vec::new();
    let mut in_manga_hunk = false;
    for line in patch.lines() {
        if line.starts_with("@@") {
            in_manga_hunk = line.to_lowercase().contains("manga");
            if in_manga_hunk {
                interesting.push(line);
            }
            continue;
        }
        if line.contains("## ▷ Manga") || line.contains("## Manga") {
            in_manga_hunk = true;
        } else if in_manga_hunk {
            let stripped = line.trim_start_matches(['+', '-', ' ']);
            if (stripped.starts_with("## ") || stripped.starts_with("### "))
                && !stripped.to_lowercase().contains("manga")
            {
                in_manga_hunk = false;
            }
        }
        if in_manga_hunk && (line.starts_with('+') || line.starts_with('-')) {
            interesting.push(line);
        }
    }
    if interesting.is_empty() {
        for line in patch.lines() {
            if (line.starts_with('+') || line.starts_with('-'))
                && (line.contains('⭐') || line.to_lowercase().contains("manga"))
            {
                interesting.push(line);
            }
        }
    }
    if interesting.is_empty() {
        "This commit updated other sections of docs/reading.md (no # Manga changes).".to_owned()
    } else {
        interesting
            .into_iter()
            .take(60)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn current_workspace_dir() -> Option<PathBuf> {
    let raw = option_env!("KOHARU_WORKSPACE_DIR").unwrap_or("").trim();
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(raw);
    (p.is_dir() && p.join("Cargo.toml").is_file()).then_some(p)
}

fn pinned_koharu_extensions_rev() -> String {
    if let Some(ws) = current_workspace_dir()
        && let Ok(content) = std::fs::read_to_string(ws.join("Cargo.toml"))
    {
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("koharu-extensions")
                && let Some(idx) = trimmed.find("rev")
            {
                let rest = &trimmed[idx + 3..];
                if let Some(s) = rest.find('"') {
                    let after = &rest[s + 1..];
                    if let Some(e) = after.find('"') {
                        let rev = after[..e].trim();
                        if !rev.is_empty() {
                            return rev.to_owned();
                        }
                    }
                }
            }
        }
    }
    option_env!("KOHARU_EXTENSIONS_REV")
        .unwrap_or("")
        .trim()
        .to_owned()
}

pub async fn run_full_check(data_dir: &Path) -> Result<ExtensionCheckerState> {
    let client = http_client()?;
    let gh = github_client()?;

    let mut history = load_history_file(data_dir);
    let previous = history
        .iter()
        .find(|s| !s.sites.is_empty() || !s.extensions.is_empty())
        .cloned();

    let ((curated_entries, source_errors), repo_exts, koharu_commits) = tokio::join!(
        fetch_curated_lists(&client),
        fetch_all_mihon_repos(&client),
        fetch_github_commits(
            &gh,
            "koharu-rs/extensions",
            "Koharu Built-in Extensions",
            None,
            false,
            true,
        )
    );

    let ext_dir = anymex_extensions_dir();
    let installed_jars = ext_dir
        .as_deref()
        .map(scan_installed_anymex_jars)
        .unwrap_or_default();

    let report = build_report(
        curated_entries,
        source_errors,
        installed_jars,
        repo_exts,
        koharu_commits,
        ext_dir,
        previous.as_ref(),
    );

    let current_sites = snapshot_sites_from_report(&report, previous.as_ref());
    let current_exts = snapshot_extensions_from_report(&report);
    let changes = compute_snapshot_changes(
        previous.as_ref(),
        &current_sites,
        &current_exts,
        &report.source_errors,
    );

    if previous.is_none() || !changes.is_empty() {
        let trigger = if previous.is_none() {
            "baseline"
        } else {
            "check"
        };
        let snap = CheckerHistorySnapshot {
            id: format!(
                "{}",
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis()
            ),
            timestamp: report.checked_at.clone(),
            trigger: trigger.to_owned(),
            summary: summarize_changes(&changes, &report),
            changes,
            sites: current_sites,
            extensions: current_exts,
        };
        history.insert(0, snap);
        if history.len() > MAX_SNAPSHOTS {
            history.truncate(MAX_SNAPSHOTS);
        }
        let _ = save_history_file(data_dir, &history);
    }

    Ok(ExtensionCheckerState {
        report: Some(report),
        history,
    })
}

fn build_report(
    curated_entries: Vec<CuratedSiteEntry>,
    source_errors: Vec<SourceErrorItem>,
    installed_jars: Vec<InstalledJarInfo>,
    repo_exts: Vec<RepoExtensionInfo>,
    koharu_commits: Vec<ExtensionUpstreamCommit>,
    ext_dir: Option<PathBuf>,
    previous: Option<&CheckerHistorySnapshot>,
) -> ExtensionCheckerReport {
    let checked_at = now_iso_utc();
    let repos_loaded = !repo_exts.is_empty();
    let error_sources: HashSet<CuratedSourceId> =
        source_errors.iter().map(|e| e.source_id).collect();

    // 1. Build unified extension pool (deduplicated by pkgName, highest repo version wins).
    let mut pool_by_key: HashMap<String, PoolEntry> = HashMap::new();

    for jar in &installed_jars {
        let key = format!("pkg:{}", jar.pkg.to_lowercase());
        let jar_is_canonical = jar
            .jar_path
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|stem| stem.eq_ignore_ascii_case(&jar.pkg));
        match pool_by_key.get_mut(&key) {
            None => {
                pool_by_key.insert(
                    key.clone(),
                    PoolEntry {
                        key,
                        pkg_name: Some(jar.pkg.clone()),
                        source_id: Some(jar.pkg.clone()),
                        name: jar.name.clone(),
                        lang: jar.lang.clone(),
                        icon_url: None,
                        repo_url: None,
                        installed_version: (!jar.version.is_empty()).then(|| jar.version.clone()),
                        latest_version: None,
                        is_installed: true,
                        is_builtin_koharu: false,
                        urls: Vec::new(),
                        hosts: Vec::new(),
                        normalized_name: normalize_identifier(&jar.name),
                        pkg_suffix: extract_pkg_suffix(&jar.pkg),
                    },
                );
            }
            Some(existing) => {
                let cmp = match (&existing.installed_version, jar.version.is_empty()) {
                    (_, true) => std::cmp::Ordering::Less,
                    (None, false) => std::cmp::Ordering::Greater,
                    (Some(prev), false) => compare_versions(&jar.version, prev),
                };
                if cmp.is_gt() || (cmp.is_eq() && jar_is_canonical) {
                    existing.installed_version = Some(jar.version.clone());
                    if !jar.name.is_empty() {
                        existing.name = jar.name.clone();
                        existing.normalized_name = normalize_identifier(&jar.name);
                    }
                }
            }
        }
    }

    for repo_ext in &repo_exts {
        let key = if !repo_ext.pkg.is_empty() {
            format!("pkg:{}", repo_ext.pkg.to_lowercase())
        } else {
            format!(
                "name:{}:{}",
                normalize_identifier(&repo_ext.name),
                repo_ext.lang.to_lowercase()
            )
        };
        let entry = pool_by_key.entry(key.clone()).or_insert_with(|| PoolEntry {
            key,
            pkg_name: (!repo_ext.pkg.is_empty()).then(|| repo_ext.pkg.clone()),
            source_id: (!repo_ext.pkg.is_empty()).then(|| repo_ext.pkg.clone()),
            name: repo_ext.name.clone(),
            lang: repo_ext.lang.clone(),
            icon_url: repo_ext.icon_url.clone(),
            repo_url: Some(repo_ext.repo_url.clone()),
            installed_version: None,
            latest_version: None,
            is_installed: false,
            is_builtin_koharu: false,
            urls: Vec::new(),
            hosts: Vec::new(),
            normalized_name: normalize_identifier(&repo_ext.name),
            pkg_suffix: extract_pkg_suffix(&repo_ext.pkg),
        });

        let should_replace_latest = match &entry.latest_version {
            None => true,
            Some(prev) => compare_versions(prev, &repo_ext.version).is_lt(),
        };
        if should_replace_latest {
            entry.latest_version = (!repo_ext.version.is_empty()).then(|| repo_ext.version.clone());
            entry.repo_url = Some(repo_ext.repo_url.clone());
            if !repo_ext.name.is_empty() {
                entry.name = repo_ext.name.clone();
                entry.normalized_name = normalize_identifier(&repo_ext.name);
            }
            if entry.icon_url.is_none() {
                entry.icon_url = repo_ext.icon_url.clone();
            }
        }
        for u in &repo_ext.base_urls {
            entry.add_url(u);
        }
    }

    let pool: Vec<&PoolEntry> = pool_by_key.values().collect();
    let prev_sites_by_id: HashMap<&str, &SnapshotSiteRecord> = previous
        .map(|p| p.sites.iter().map(|s| (s.id.as_str(), s)).collect())
        .unwrap_or_default();

    // 2. Match curated entries + mirrors against built-in koharu-extensions AND Mihon pool.
    let mut builtin_curated_hits: HashMap<&str, Vec<String>> = HashMap::new();
    let mut curated_results = Vec::with_capacity(curated_entries.len());
    let mut matched_installed_keys: HashSet<String> = HashSet::new();
    let mut matched_curated_by_key: HashMap<String, &CuratedSiteEntry> = HashMap::new();
    let mut total_mirrors = 0u32;
    let mut installed_curated_count = 0u32;
    let mut new_since_last = 0u32;

    for site in &curated_entries {
        let active_mirrors = site.active_mirrors();
        let retired_mirrors = site.retired_mirrors();
        total_mirrors += (active_mirrors.len() + retired_mirrors.len()) as u32;

        let mut active_hosts = HashSet::new();
        let primary_host_info = parse_host_info(&site.primary_url);
        if let Some(info) = &primary_host_info {
            active_hosts.insert(info.full_host.clone());
            active_hosts.insert(info.normalized_host.clone());
        }
        for m in &active_mirrors {
            if let Some(info) = parse_host_info(&m.url) {
                active_hosts.insert(info.full_host);
                active_hosts.insert(info.normalized_host);
            }
        }

        let mut matches_by_key: HashMap<String, MatchedExtensionRecord> = HashMap::new();
        let mut supported_by_gallery = false;

        // Check Koharu built-in extensions directly via `ext.reads(&url)`.
        let mut candidate_urls = vec![site.primary_url.as_str()];
        candidate_urls.extend(active_mirrors.iter().map(|m| m.url.as_str()));
        for url_str in candidate_urls {
            if let Ok(parsed) = Url::parse(url_str)
                && let Some(ext) = koharu_extensions::find(&parsed)
            {
                supported_by_gallery = true;
                let hits = builtin_curated_hits.entry(ext.id()).or_default();
                if !hits.contains(&site.name) {
                    hits.push(site.name.clone());
                }
                let key = format!("koharu:{}", ext.id());
                matches_by_key
                    .entry(key.clone())
                    .or_insert_with(|| MatchedExtensionRecord {
                        stable_key: key,
                        pkg_name: Some(format!("koharu.builtin.{}", ext.id())),
                        source_id: Some(ext.id().to_owned()),
                        name: format!("{} (Koharu Built-in)", ext.name()),
                        lang: "built-in".to_owned(),
                        base_url: Some(site.primary_url.clone()),
                        icon_url: site.icon_url.clone(),
                        repo_url: Some("https://github.com/koharu-rs/extensions".to_owned()),
                        installed_version: Some(
                            pinned_koharu_extensions_rev()
                                .chars()
                                .take(7)
                                .collect::<String>(),
                        ),
                        latest_version: koharu_commits.first().map(|c| c.short_sha.clone()),
                        is_installed: true,
                        has_update: false,
                        is_removed_from_repo: false,
                        is_builtin_koharu: true,
                        matched_via: "koharu-builtin".to_owned(),
                        matched_url: Some(url_str.to_owned()),
                        domain_drifted: false,
                        curated_site_name: Some(site.name.clone()),
                        curated_source_id: Some(site.source_id),
                    });
            }
        }

        let consider = |matches_by_key: &mut HashMap<String, MatchedExtensionRecord>,
                        candidate: &PoolEntry,
                        via: String,
                        matched_url: Option<String>| {
            if let Some(existing) = matches_by_key.get(&candidate.key)
                && match_priority(&existing.matched_via) <= match_priority(&via)
            {
                return;
            }
            let is_removed = candidate.is_installed
                && repos_loaded
                && candidate.latest_version.is_none()
                && !is_local_only_extension(candidate);
            let domain_drifted = if !candidate.hosts.is_empty() && !active_hosts.is_empty() {
                !candidate.hosts.iter().any(|h| {
                    active_hosts.contains(&h.full_host) || active_hosts.contains(&h.normalized_host)
                })
            } else {
                false
            };
            matches_by_key.insert(
                candidate.key.clone(),
                MatchedExtensionRecord {
                    stable_key: candidate.key.clone(),
                    pkg_name: candidate.pkg_name.clone(),
                    source_id: candidate.source_id.clone(),
                    name: candidate.name.clone(),
                    lang: candidate.lang.clone(),
                    base_url: candidate.primary_url(),
                    icon_url: candidate.icon_url.clone(),
                    repo_url: candidate.repo_url.clone(),
                    installed_version: candidate.installed_version.clone(),
                    latest_version: candidate.latest_version.clone(),
                    is_installed: candidate.is_installed,
                    has_update: candidate.has_update(),
                    is_removed_from_repo: is_removed,
                    is_builtin_koharu: false,
                    matched_via: via,
                    matched_url,
                    domain_drifted,
                    curated_site_name: Some(site.name.clone()),
                    curated_source_id: Some(site.source_id),
                },
            );
        };

        if let Some(info) = &primary_host_info {
            for c in &pool {
                if candidate_matches_host(c, info) {
                    consider(
                        &mut matches_by_key,
                        c,
                        "primary".to_owned(),
                        Some(site.primary_url.clone()),
                    );
                }
            }
        }
        for m in &active_mirrors {
            if let Some(info) = parse_host_info(&m.url) {
                for c in &pool {
                    if candidate_matches_host(c, &info) {
                        consider(
                            &mut matches_by_key,
                            c,
                            format!("mirror:{}", m.label),
                            Some(m.url.clone()),
                        );
                    }
                }
            }
        }
        for m in &retired_mirrors {
            if let Some(info) = parse_host_info(&m.url) {
                for c in &pool {
                    if candidate_matches_host(c, &info) {
                        consider(
                            &mut matches_by_key,
                            c,
                            format!("retired-mirror:{}", m.label),
                            Some(m.url.clone()),
                        );
                    }
                }
            }
        }
        let name_tokens = extract_curated_name_tokens(&site.name);
        if !name_tokens.is_empty() {
            for c in &pool {
                if candidate_matches_name_tokens(c, &name_tokens) {
                    consider(
                        &mut matches_by_key,
                        c,
                        "name".to_owned(),
                        Some(site.primary_url.clone()),
                    );
                }
            }
        }

        let mut matches: Vec<MatchedExtensionRecord> = matches_by_key.into_values().collect();
        matches.sort_by(|a, b| {
            match_priority(&a.matched_via)
                .cmp(&match_priority(&b.matched_via))
                .then_with(|| b.is_installed.cmp(&a.is_installed))
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });

        for m in &matches {
            if m.is_installed && !m.is_builtin_koharu {
                matched_installed_keys.insert(m.stable_key.clone());
            }
            matched_curated_by_key
                .entry(m.stable_key.clone())
                .or_insert(site);
        }

        let prev_site = prev_sites_by_id.get(site.id.as_str()).copied();
        let has_prev_for_source =
            previous.is_some_and(|p| p.sites.iter().any(|s| s.source_id == site.source_id));
        let is_newly_added = has_prev_for_source && prev_site.is_none();
        if is_newly_added {
            new_since_last += 1;
        }

        let mut added_mirrors = Vec::new();
        let mut removed_mirrors = Vec::new();
        let mut primary_changed_from = None;
        if let Some(prev) = prev_site {
            if norm_url(&prev.primary_url) != norm_url(&site.primary_url) {
                primary_changed_from = Some(prev.primary_url.clone());
            }
            let prev_norms: HashSet<String> =
                prev.active_mirrors.iter().map(|u| norm_url(u)).collect();
            let curr_norms: HashSet<String> =
                active_mirrors.iter().map(|m| norm_url(&m.url)).collect();
            for m in &active_mirrors {
                if !prev_norms.contains(&norm_url(&m.url)) {
                    added_mirrors.push(m.url.clone());
                }
            }
            for old_u in &prev.active_mirrors {
                if !curr_norms.contains(&norm_url(old_u)) {
                    removed_mirrors.push(old_u.clone());
                }
            }
        }

        if matches.iter().any(|m| m.is_installed) {
            installed_curated_count += 1;
        }

        curated_results.push(CuratedSiteCheckResult {
            entry: site.clone(),
            matches,
            is_newly_added_to_list: is_newly_added,
            added_mirrors,
            removed_mirrors,
            primary_url_changed_from: primary_changed_from,
            supported_by_koharu_gallery: supported_by_gallery,
        });
    }

    // 3. Collect updates + unlisted installed extensions.
    let mut updates_by_key: HashMap<String, MatchedExtensionRecord> = HashMap::new();
    for site_res in &curated_results {
        for m in &site_res.matches {
            if m.is_installed && m.has_update {
                updates_by_key
                    .entry(m.stable_key.clone())
                    .or_insert_with(|| m.clone());
            }
        }
    }

    let mut unlisted = Vec::new();
    for entry in &pool {
        if !entry.is_installed || matched_installed_keys.contains(&entry.key) {
            continue;
        }
        let is_removed =
            repos_loaded && entry.latest_version.is_none() && !is_local_only_extension(entry);
        let record = MatchedExtensionRecord {
            stable_key: entry.key.clone(),
            pkg_name: entry.pkg_name.clone(),
            source_id: entry.source_id.clone(),
            name: entry.name.clone(),
            lang: entry.lang.clone(),
            base_url: entry.primary_url(),
            icon_url: entry.icon_url.clone(),
            repo_url: entry.repo_url.clone(),
            installed_version: entry.installed_version.clone(),
            latest_version: entry.latest_version.clone(),
            is_installed: true,
            has_update: entry.has_update(),
            is_removed_from_repo: is_removed,
            is_builtin_koharu: false,
            matched_via: "unlisted".to_owned(),
            matched_url: None,
            domain_drifted: false,
            curated_site_name: None,
            curated_source_id: None,
        };
        if record.has_update {
            updates_by_key
                .entry(record.stable_key.clone())
                .or_insert_with(|| record.clone());
        }
        unlisted.push(UnlistedExtensionRecord { extension: record });
    }
    unlisted.sort_by(|a, b| {
        a.extension
            .name
            .to_lowercase()
            .cmp(&b.extension.name.to_lowercase())
    });

    // 4. Collect removed entries (dropped from curated lists OR removed from repos).
    let mut removed = Vec::new();
    let mut removed_ext_keys = HashSet::new();
    let current_site_ids: HashSet<&str> = curated_entries.iter().map(|e| e.id.as_str()).collect();

    if let Some(prev) = previous {
        for old_site in &prev.sites {
            if error_sources.contains(&old_site.source_id)
                || current_site_ids.contains(old_site.id.as_str())
            {
                continue;
            }
            let mut still_installed = None;
            for key in &old_site.matched_ext_keys {
                if let Some(pe) = pool_by_key.get(key)
                    && pe.is_installed
                {
                    let also_removed_repo =
                        repos_loaded && pe.latest_version.is_none() && !is_local_only_extension(pe);
                    still_installed = Some(MatchedExtensionRecord {
                        stable_key: pe.key.clone(),
                        pkg_name: pe.pkg_name.clone(),
                        source_id: pe.source_id.clone(),
                        name: pe.name.clone(),
                        lang: pe.lang.clone(),
                        base_url: pe.primary_url(),
                        icon_url: pe.icon_url.clone(),
                        repo_url: pe.repo_url.clone(),
                        installed_version: pe.installed_version.clone(),
                        latest_version: pe.latest_version.clone(),
                        is_installed: true,
                        has_update: pe.has_update(),
                        is_removed_from_repo: also_removed_repo,
                        is_builtin_koharu: false,
                        matched_via: "removed-site".to_owned(),
                        matched_url: Some(old_site.primary_url.clone()),
                        domain_drifted: false,
                        curated_site_name: Some(old_site.name.clone()),
                        curated_source_id: Some(old_site.source_id),
                    });
                    removed_ext_keys.insert(pe.key.clone());
                    break;
                }
            }
            let reason = if still_installed
                .as_ref()
                .is_some_and(|e| e.is_removed_from_repo)
            {
                RemovedReason::DroppedAndRemovedFromRepo
            } else {
                RemovedReason::DroppedFromCuratedList
            };
            removed.push(RemovedExtensionRecord {
                reason,
                title: old_site.name.clone(),
                site_id: Some(old_site.id.clone()),
                source_id: Some(old_site.source_id),
                primary_url: Some(old_site.primary_url.clone()),
                last_seen_at: Some(prev.timestamp.clone()),
                mirrors: old_site
                    .active_mirrors
                    .iter()
                    .map(|u| CuratedMirrorLink {
                        label: Url::parse(u)
                            .ok()
                            .and_then(|p| p.host_str().map(str::to_owned))
                            .unwrap_or_else(|| u.clone()),
                        url: u.clone(),
                        retired: false,
                        is_community: false,
                    })
                    .collect(),
                extension: still_installed,
            });
        }
    }

    if repos_loaded {
        for entry in &pool {
            if !entry.is_installed
                || entry.latest_version.is_some()
                || is_local_only_extension(entry)
                || removed_ext_keys.contains(&entry.key)
            {
                continue;
            }
            let curated_site = matched_curated_by_key.get(&entry.key).copied();
            removed.push(RemovedExtensionRecord {
                reason: RemovedReason::RemovedFromRepo,
                title: entry.name.clone(),
                site_id: curated_site.map(|s| s.id.clone()),
                source_id: curated_site.map(|s| s.source_id),
                primary_url: entry
                    .primary_url()
                    .or_else(|| curated_site.map(|s| s.primary_url.clone())),
                last_seen_at: None,
                mirrors: Vec::new(),
                extension: Some(MatchedExtensionRecord {
                    stable_key: entry.key.clone(),
                    pkg_name: entry.pkg_name.clone(),
                    source_id: entry.source_id.clone(),
                    name: entry.name.clone(),
                    lang: entry.lang.clone(),
                    base_url: entry.primary_url(),
                    icon_url: entry.icon_url.clone(),
                    repo_url: entry.repo_url.clone(),
                    installed_version: entry.installed_version.clone(),
                    latest_version: None,
                    is_installed: true,
                    has_update: false,
                    is_removed_from_repo: true,
                    is_builtin_koharu: false,
                    matched_via: "removed-from-repo".to_owned(),
                    matched_url: None,
                    domain_drifted: false,
                    curated_site_name: curated_site.map(|s| s.name.clone()),
                    curated_source_id: curated_site.map(|s| s.source_id),
                }),
            });
        }
    }

    // 5. Slices: updates, missing/latest, mirrors, and Koharu built-in status.
    let mut updates: Vec<MatchedExtensionRecord> = updates_by_key.into_values().collect();
    updates.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));

    let mut missing_installable: Vec<CuratedSiteCheckResult> = curated_results
        .iter()
        .filter(|r| {
            r.is_newly_added_to_list
                || r.matches.is_empty()
                || r.matches
                    .iter()
                    .any(|m| !m.is_installed && !m.is_builtin_koharu)
        })
        .cloned()
        .collect();
    missing_installable.sort_by(|a, b| {
        let a_has_inst = a
            .matches
            .iter()
            .any(|m| !m.is_installed && !m.is_builtin_koharu);
        let b_has_inst = b
            .matches
            .iter()
            .any(|m| !m.is_installed && !m.is_builtin_koharu);
        b.is_newly_added_to_list
            .cmp(&a.is_newly_added_to_list)
            .then_with(|| b_has_inst.cmp(&a_has_inst))
            .then_with(|| {
                a.entry
                    .name
                    .to_lowercase()
                    .cmp(&b.entry.name.to_lowercase())
            })
    });

    let mut missing_keys = HashSet::new();
    for s in &missing_installable {
        for m in &s.matches {
            if !m.is_installed && !m.is_builtin_koharu {
                missing_keys.insert(m.stable_key.clone());
            }
        }
    }

    let mirror_results: Vec<CuratedSiteCheckResult> = curated_results
        .iter()
        .filter(|r| {
            !r.entry.active_mirrors().is_empty()
                || !r.entry.retired_mirrors().is_empty()
                || r.matches.len() > 1
                || r.matches.iter().any(|m| m.domain_drifted)
        })
        .cloned()
        .collect();

    // Built-in Koharu extensions status.
    let pinned_rev = pinned_koharu_extensions_rev();
    let latest_commit = koharu_commits.first();
    let behind_count = if pinned_rev.is_empty() {
        0
    } else if let Some(pos) = koharu_commits
        .iter()
        .position(|c| c.sha.starts_with(&pinned_rev) || pinned_rev.starts_with(&c.sha))
    {
        pos as u32
    } else if !koharu_commits.is_empty() {
        koharu_commits.len() as u32
    } else {
        0
    };

    let builtin_sites: Vec<BuiltinSiteInfo> = EXTENSIONS
        .iter()
        .map(|ext| BuiltinSiteInfo {
            id: ext.id().to_owned(),
            name: ext.name().to_owned(),
            matched_curated_names: builtin_curated_hits
                .get(ext.id())
                .cloned()
                .unwrap_or_default(),
        })
        .collect();

    let builtin_status = BuiltinExtensionsStatus {
        pinned_rev,
        latest_rev: latest_commit.map(|c| c.sha.clone()),
        latest_date: latest_commit.map(|c| c.date.clone()),
        latest_message: latest_commit.map(|c| c.message.clone()),
        behind_count,
        can_update_local_workspace: current_workspace_dir().is_some(),
        builtin_sites,
        recent_commits: koharu_commits,
    };

    ExtensionCheckerReport {
        checked_at,
        anymex_detected: ext_dir.is_some(),
        anymex_extensions_dir: ext_dir.map(|p| p.to_string_lossy().into_owned()),
        source_errors,
        total_curated_sites: curated_entries.len() as u32,
        total_mirrors,
        installed_curated_count,
        missing_extension_count: missing_keys.len() as u32,
        new_since_last_snapshot_count: new_since_last,
        curated_results,
        updates,
        missing_installable,
        removed,
        mirror_results,
        unlisted,
        builtin_status,
    }
}

fn snapshot_sites_from_report(
    report: &ExtensionCheckerReport,
    previous: Option<&CheckerHistorySnapshot>,
) -> Vec<SnapshotSiteRecord> {
    let failed_sources: HashSet<CuratedSourceId> =
        report.source_errors.iter().map(|e| e.source_id).collect();
    let mut out = Vec::new();
    for r in &report.curated_results {
        out.push(SnapshotSiteRecord {
            id: r.entry.id.clone(),
            source_id: r.entry.source_id,
            name: r.entry.name.clone(),
            primary_url: r.entry.primary_url.clone(),
            active_mirrors: r
                .entry
                .active_mirrors()
                .into_iter()
                .map(|m| m.url.clone())
                .collect(),
            retired_mirrors: r
                .entry
                .retired_mirrors()
                .into_iter()
                .map(|m| m.url.clone())
                .collect(),
            matched_ext_keys: r
                .matches
                .iter()
                .filter(|m| !m.is_builtin_koharu)
                .map(|m| m.stable_key.clone())
                .collect(),
        });
    }
    if let Some(prev) = previous {
        for old in &prev.sites {
            if failed_sources.contains(&old.source_id) {
                out.push(old.clone());
            }
        }
    }
    out
}

fn snapshot_extensions_from_report(
    report: &ExtensionCheckerReport,
) -> Vec<SnapshotExtensionRecord> {
    let mut by_key: HashMap<String, SnapshotExtensionRecord> = HashMap::new();
    for r in &report.curated_results {
        for m in &r.matches {
            if !m.is_installed || m.is_builtin_koharu {
                continue;
            }
            by_key.insert(
                m.stable_key.clone(),
                SnapshotExtensionRecord {
                    key: m.stable_key.clone(),
                    pkg_name: m.pkg_name.clone(),
                    name: m.name.clone(),
                    lang: m.lang.clone(),
                    version: m.installed_version.clone().unwrap_or_default(),
                    latest_version: m.latest_version.clone(),
                    base_url: m.base_url.clone(),
                    repo_url: m.repo_url.clone(),
                    in_curated_list: true,
                },
            );
        }
    }
    for u in &report.unlisted {
        let m = &u.extension;
        by_key
            .entry(m.stable_key.clone())
            .or_insert_with(|| SnapshotExtensionRecord {
                key: m.stable_key.clone(),
                pkg_name: m.pkg_name.clone(),
                name: m.name.clone(),
                lang: m.lang.clone(),
                version: m.installed_version.clone().unwrap_or_default(),
                latest_version: m.latest_version.clone(),
                base_url: m.base_url.clone(),
                repo_url: m.repo_url.clone(),
                in_curated_list: false,
            });
    }
    by_key.into_values().collect()
}

fn compute_snapshot_changes(
    previous: Option<&CheckerHistorySnapshot>,
    current_sites: &[SnapshotSiteRecord],
    current_exts: &[SnapshotExtensionRecord],
    source_errors: &[SourceErrorItem],
) -> Vec<HistoryChangeItem> {
    let Some(prev) = previous else {
        return vec![HistoryChangeItem {
            kind: "baseline".to_owned(),
            title: "Initial baseline captured".to_owned(),
            detail: format!(
                "{} curated sites tracked · {} installed extensions",
                current_sites.len(),
                current_exts.len()
            ),
            url: None,
            source_id: None,
        }];
    };

    let failed: HashSet<CuratedSourceId> = source_errors.iter().map(|e| e.source_id).collect();
    let prev_sites: HashMap<&str, &SnapshotSiteRecord> =
        prev.sites.iter().map(|s| (s.id.as_str(), s)).collect();
    let curr_sites: HashMap<&str, &SnapshotSiteRecord> =
        current_sites.iter().map(|s| (s.id.as_str(), s)).collect();

    let mut changes = Vec::new();
    for site in current_sites {
        if failed.contains(&site.source_id) {
            continue;
        }
        let Some(old) = prev_sites.get(site.id.as_str()).copied() else {
            changes.push(HistoryChangeItem {
                kind: "site_added".to_owned(),
                title: format!("Added: {}", site.name),
                detail: format!("{} · {}", site.source_id.short_label(), site.primary_url),
                url: Some(site.primary_url.clone()),
                source_id: Some(site.source_id.as_str().to_owned()),
            });
            continue;
        };
        if norm_url(&old.primary_url) != norm_url(&site.primary_url) {
            changes.push(HistoryChangeItem {
                kind: "site_domain_changed".to_owned(),
                title: format!("Domain changed: {}", site.name),
                detail: format!("{} → {}", old.primary_url, site.primary_url),
                url: Some(site.primary_url.clone()),
                source_id: Some(site.source_id.as_str().to_owned()),
            });
        }
        let old_m: HashSet<String> = old.active_mirrors.iter().map(|u| norm_url(u)).collect();
        let new_m: HashSet<String> = site.active_mirrors.iter().map(|u| norm_url(u)).collect();
        for m in &site.active_mirrors {
            if !old_m.contains(&norm_url(m)) {
                changes.push(HistoryChangeItem {
                    kind: "mirror_added".to_owned(),
                    title: format!("Mirror added for {}", site.name),
                    detail: m.clone(),
                    url: Some(m.clone()),
                    source_id: Some(site.source_id.as_str().to_owned()),
                });
            }
        }
        for m in &old.active_mirrors {
            if !new_m.contains(&norm_url(m)) {
                changes.push(HistoryChangeItem {
                    kind: "mirror_removed".to_owned(),
                    title: format!("Mirror removed for {}", site.name),
                    detail: m.clone(),
                    url: Some(m.clone()),
                    source_id: Some(site.source_id.as_str().to_owned()),
                });
            }
        }
    }

    for old in &prev.sites {
        if failed.contains(&old.source_id) {
            continue;
        }
        if !curr_sites.contains_key(old.id.as_str()) {
            changes.push(HistoryChangeItem {
                kind: "site_removed".to_owned(),
                title: format!("Removed from list: {}", old.name),
                detail: format!("{} · {}", old.source_id.short_label(), old.primary_url),
                url: Some(old.primary_url.clone()),
                source_id: Some(old.source_id.as_str().to_owned()),
            });
        }
    }

    let prev_exts: HashMap<&str, &SnapshotExtensionRecord> = prev
        .extensions
        .iter()
        .map(|e| (e.key.as_str(), e))
        .collect();
    let curr_exts: HashMap<&str, &SnapshotExtensionRecord> =
        current_exts.iter().map(|e| (e.key.as_str(), e)).collect();

    for ext in current_exts {
        match prev_exts.get(ext.key.as_str()).copied() {
            None => changes.push(HistoryChangeItem {
                kind: "ext_installed".to_owned(),
                title: format!("Installed: {}", ext.name),
                detail: if ext.version.is_empty() {
                    ext.key.clone()
                } else {
                    format!("v{}", ext.version)
                },
                url: ext.base_url.clone(),
                source_id: None,
            }),
            Some(old)
                if !ext.version.is_empty()
                    && !old.version.is_empty()
                    && old.version != ext.version =>
            {
                changes.push(HistoryChangeItem {
                    kind: "ext_updated".to_owned(),
                    title: format!("Updated: {}", ext.name),
                    detail: format!("v{} → v{}", old.version, ext.version),
                    url: ext.base_url.clone(),
                    source_id: None,
                });
            }
            Some(old)
                if ext.latest_version.is_some()
                    && ext.latest_version != old.latest_version
                    && compare_versions(
                        &ext.version,
                        ext.latest_version.as_deref().unwrap_or(""),
                    )
                    .is_lt() =>
            {
                changes.push(HistoryChangeItem {
                    kind: "ext_update_detected".to_owned(),
                    title: format!("New repo version: {}", ext.name),
                    detail: format!(
                        "v{} → v{} available",
                        ext.version,
                        ext.latest_version.as_deref().unwrap_or("")
                    ),
                    url: ext.base_url.clone(),
                    source_id: None,
                });
            }
            _ => {}
        }
    }

    for old in &prev.extensions {
        if !curr_exts.contains_key(old.key.as_str()) {
            changes.push(HistoryChangeItem {
                kind: "ext_uninstalled".to_owned(),
                title: format!("Removed extension: {}", old.name),
                detail: if old.version.is_empty() {
                    old.key.clone()
                } else {
                    format!("was v{}", old.version)
                },
                url: old.base_url.clone(),
                source_id: None,
            });
        }
    }

    changes
}

fn summarize_changes(changes: &[HistoryChangeItem], report: &ExtensionCheckerReport) -> String {
    if changes.is_empty() {
        return format!(
            "{} sites checked · {} updates",
            report.total_curated_sites,
            report.updates.len()
        );
    }
    if changes.len() == 1 {
        return format!("{} ({})", changes[0].title, changes[0].detail);
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for c in changes {
        *counts.entry(c.kind.as_str()).or_insert(0) += 1;
    }
    let labels = [
        ("site_added", "added"),
        ("site_removed", "removed"),
        ("site_domain_changed", "domain changed"),
        ("mirror_added", "mirrors added"),
        ("mirror_removed", "mirrors removed"),
        ("ext_installed", "installed"),
        ("ext_updated", "updated"),
        ("ext_uninstalled", "uninstalled"),
        ("ext_update_detected", "new versions"),
    ];
    let parts: Vec<String> = labels
        .iter()
        .filter_map(|(k, label)| counts.get(k).map(|n| format!("{n} {label}")))
        .collect();
    if parts.is_empty() {
        format!("{} changes", changes.len())
    } else {
        parts.join(" · ")
    }
}

pub fn trigger_anymex_extension_action(
    data_dir: &Path,
    action: &str,
    pkg_name: Option<&str>,
) -> Result<ExtensionActionResult> {
    let clean_action = action.trim().to_lowercase();
    if !matches!(
        clean_action.as_str(),
        "checker" | "install" | "update" | "uninstall" | "update-all"
    ) {
        bail!("unsupported extension action: {action}");
    }

    // For uninstall when Better AnymeX isn't installed or direct removal is possible,
    // prefer delegating to Better AnymeX if bundle exists so runtime state stays synced.
    let mut url = Url::parse(&format!("anymex://extensions/{clean_action}"))?;
    if let Some(pkg) = pkg_name.map(str::trim).filter(|s| !s.is_empty()) {
        url.query_pairs_mut().append_pair("pkg", pkg);
    }

    #[cfg(target_os = "macos")]
    {
        if let Some(bundle) = find_anymex_macos_bundle() {
            let status = std::process::Command::new("/usr/bin/open")
                .arg("-a")
                .arg(&bundle)
                .arg(url.as_str())
                .status()
                .with_context(|| format!("failed to open {}", bundle.display()))?;
            if status.success() {
                return Ok(ExtensionActionResult {
                    ok: true,
                    message: format!(
                        "Sent '{clean_action}'{} to Better AnymeX",
                        pkg_name.map(|p| format!(" ({p})")).unwrap_or_default()
                    ),
                    delegated_to_anymex: true,
                });
            }
        }
    }

    // Fallback for uninstall if Better AnymeX app bundle wasn't found: safely remove local JAR.
    if clean_action == "uninstall"
        && let Some(pkg) = pkg_name.map(str::trim).filter(|s| !s.is_empty())
        && let Some(ext_dir) = anymex_extensions_dir()
    {
        let canonical_dir = std::fs::canonicalize(&ext_dir)?;
        let jars = scan_installed_anymex_jars(&ext_dir);
        let mut removed = 0usize;
        for jar in jars {
            if jar.pkg.eq_ignore_ascii_case(pkg) {
                let canonical_jar = std::fs::canonicalize(&jar.jar_path)?;
                if canonical_jar.parent() == Some(canonical_dir.as_path()) {
                    fs_err::remove_file(&canonical_jar)?;
                    removed += 1;
                }
            }
        }
        if removed > 0 {
            let mut history = load_history_file(data_dir);
            let snap = CheckerHistorySnapshot {
                id: format!(
                    "{}",
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis()
                ),
                timestamp: now_iso_utc(),
                trigger: "uninstall".to_owned(),
                summary: format!("Uninstalled {pkg}"),
                changes: vec![HistoryChangeItem {
                    kind: "ext_uninstalled".to_owned(),
                    title: format!("Uninstalled: {pkg}"),
                    detail: "Removed local extension JAR".to_owned(),
                    url: None,
                    source_id: None,
                }],
                sites: history.first().map(|h| h.sites.clone()).unwrap_or_default(),
                extensions: history
                    .first()
                    .map(|h| {
                        h.extensions
                            .iter()
                            .filter(|e| {
                                e.pkg_name
                                    .as_deref()
                                    .is_none_or(|p| !p.eq_ignore_ascii_case(pkg))
                            })
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default(),
            };
            history.insert(0, snap);
            let _ = save_history_file(data_dir, &history);
            return Ok(ExtensionActionResult {
                ok: true,
                message: format!("Removed {pkg} from local extensions folder"),
                delegated_to_anymex: false,
            });
        }
    }

    Err(anyhow!(
        "Better AnymeX app was not found to run '{clean_action}'. Install Better AnymeX in /Applications or run the action there."
    ))
}

#[cfg(target_os = "macos")]
fn find_anymex_macos_bundle() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("/Applications/Better AnymeX.app"),
        PathBuf::from("/Applications/AnymeX.app"),
    ];
    if let Some(home) = dirs::home_dir() {
        candidates.insert(1, home.join("Applications/Better AnymeX.app"));
        candidates.push(home.join("Applications/AnymeX.app"));
    }
    candidates.into_iter().find(|candidate| candidate.is_dir())
}

pub async fn update_koharu_builtin_extensions_rev() -> Result<BuiltinUpdateResult> {
    let ws = current_workspace_dir().context(
        "No local Koharu source checkout found. Update Koharu via the app updater to get newer built-in extensions.",
    )?;
    let gh = github_client()?;
    let commits = fetch_github_commits(
        &gh,
        "koharu-rs/extensions",
        "Koharu Built-in Extensions",
        None,
        false,
        true,
    )
    .await;
    let latest = commits
        .first()
        .context("Failed to fetch latest koharu-rs/extensions commit from GitHub")?;
    let previous_rev = pinned_koharu_extensions_rev();
    if previous_rev == latest.sha {
        return Ok(BuiltinUpdateResult {
            updated: false,
            previous_rev: previous_rev.clone(),
            new_rev: latest.sha.clone(),
            message: format!(
                "Built-in koharu-extensions is already at {}",
                latest.short_sha
            ),
        });
    }

    let cargo_toml_path = ws.join("Cargo.toml");
    let raw = fs_err::read_to_string(&cargo_toml_path)?;
    let mut updated_lines = Vec::new();
    let mut replaced = false;
    for line in raw.lines() {
        if line.trim_start().starts_with("koharu-extensions")
            && !previous_rev.is_empty()
            && line.contains(&previous_rev)
        {
            updated_lines.push(line.replacen(&previous_rev, &latest.sha, 1));
            replaced = true;
        } else {
            updated_lines.push(line.to_owned());
        }
    }
    if !replaced {
        bail!("Could not locate pinned koharu-extensions revision in Cargo.toml");
    }
    let mut new_content = updated_lines.join("\n");
    if raw.ends_with('\n') {
        new_content.push('\n');
    }
    fs_err::write(&cargo_toml_path, new_content)?;

    Ok(BuiltinUpdateResult {
        updated: true,
        previous_rev,
        new_rev: latest.sha.clone(),
        message: format!(
            "Pinned koharu-extensions to {} ({}). Rebuild Better Koharu to apply the updated built-in extensions.",
            latest.short_sha, latest.message
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_everythingmoe_raws_and_mirrors() {
        let html = r#"
        <div data-rank="28" data-filter="Licensed" class="section-item">28. <a href="/s/manta" data-link="https://manta.net/">Manta</a></div>
        <div data-rank="33" data-filter="Raws" class="section-item">33. <a href="/s/nicelink22" data-link="https://a15c.com/"><img src="https://static.everythingmoe.com/icons/nicelink22.png"> nicelink (wolftoon)</a> <span class="addtag">RAW</span></div>
        <div data-rank="36" data-filter="Raws" class="section-item">36. <a href="/s/pandatoons" data-link="https://pandatoons.com/">PandaToons</a> <span class="addtag newtag">NEW</span></div>
        "#;
        let main_json: serde_json::Map<String, serde_json::Value> = serde_json::from_str(
            r#"{
              "nicelink22": {
                "positive": "Provides raw Manhwa#Large library",
                "info": "note: JP manga too",
                "altlink": "999<<https://wfwf999.com#Telegram<<https://t.me/s/wfwf_999",
                "ex-altlink": "wfwf<<https://wfwf353.com/ing"
              }
            }"#,
        )
        .unwrap();

        let entries = parse_everythingmoe_section(
            html,
            &main_json,
            CuratedSourceId::EverythingMoeManhwaRaws,
            "Raws",
        );
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].slug, "nicelink22");
        assert_eq!(entries[0].active_mirrors().len(), 1);
        assert_eq!(entries[0].active_mirrors()[0].url, "https://wfwf999.com");
        assert_eq!(entries[0].retired_mirrors().len(), 1);
        assert!(entries[1].is_new);
    }

    #[test]
    fn parses_fmhy_manga_stars_only() {
        let md = r#"
## ▷ Manga

* 🌐 **[Wotaku](https://wotaku.wiki/websites#manga)** - Manga Site Index
* ⭐ **[Kagane](https://kagane.org/)**
* ⭐ **[⁠Comix](https://comix.li/)**, [2](https://comix.st/), [3](https://comix.ws/) / [Mirrors](https://mycomix.info/) / [Discord](https://discord.com/invite/abc)
* [MangaFire](https://mangafire.to/)

## ▷ Comics
* ⭐ **[GetComics](https://getcomics.org/)**
"#;
        let entries = parse_fmhy_manga_markdown(md);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "Kagane");
        assert_eq!(entries[1].name, "Comix");
        assert_eq!(entries[1].active_mirrors().len(), 3);
    }

    #[test]
    fn matches_rotating_domains_and_guards_subdomains() {
        let curated = vec![
            CuratedSiteEntry {
                id: "everythingmoe_manhwa_raws:nicelink22".to_owned(),
                source_id: CuratedSourceId::EverythingMoeManhwaRaws,
                slug: "nicelink22".to_owned(),
                name: "nicelink (wolftoon)".to_owned(),
                primary_url: "https://a15c.com/".to_owned(),
                icon_url: None,
                rank: Some(33),
                is_new: false,
                is_starred: false,
                note: None,
                positives: vec![],
                negatives: vec![],
                mirrors: vec![CuratedMirrorLink {
                    label: "999".to_owned(),
                    url: "https://wfwf999.com".to_owned(),
                    retired: false,
                    is_community: false,
                }],
            },
            CuratedSiteEntry {
                id: "everythingmoe_manga_raws:pixivcomic".to_owned(),
                source_id: CuratedSourceId::EverythingMoeMangaRaws,
                slug: "pixivcomic".to_owned(),
                name: "Pixiv Comics".to_owned(),
                primary_url: "https://comic.pixiv.net/".to_owned(),
                icon_url: None,
                rank: Some(53),
                is_new: false,
                is_starred: false,
                note: None,
                positives: vec![],
                negatives: vec![],
                mirrors: vec![],
            },
        ];

        let installed = vec![
            InstalledJarInfo {
                pkg: "eu.kanade.tachiyomi.extension.ko.wolfdotcom".to_owned(),
                name: "Wolf.com".to_owned(),
                lang: "ko".to_owned(),
                version: "1.6.1".to_owned(),
                jar_path: PathBuf::from("/tmp/wolf.jar"),
            },
            InstalledJarInfo {
                pkg: "eu.kanade.tachiyomi.extension.all.pixiv".to_owned(),
                name: "Pixiv".to_owned(),
                lang: "all".to_owned(),
                version: "1.6.1".to_owned(),
                jar_path: PathBuf::from("/tmp/pixiv.jar"),
            },
        ];
        let repo_exts = vec![
            RepoExtensionInfo {
                pkg: "eu.kanade.tachiyomi.extension.ko.wolfdotcom".to_owned(),
                name: "Wolf.com".to_owned(),
                lang: "ko".to_owned(),
                version: "1.6.2".to_owned(),
                icon_url: None,
                repo_url: "https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb"
                    .to_owned(),
                base_urls: vec!["https://wfwf541.com".to_owned()],
            },
            RepoExtensionInfo {
                pkg: "eu.kanade.tachiyomi.extension.ja.pixivcomic".to_owned(),
                name: "Pixiv Comic".to_owned(),
                lang: "ja".to_owned(),
                version: "1.6.9".to_owned(),
                icon_url: None,
                repo_url: "https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb"
                    .to_owned(),
                base_urls: vec!["https://comic.pixiv.net".to_owned()],
            },
            RepoExtensionInfo {
                pkg: "eu.kanade.tachiyomi.extension.all.pixiv".to_owned(),
                name: "Pixiv".to_owned(),
                lang: "all".to_owned(),
                version: "1.6.1".to_owned(),
                icon_url: None,
                repo_url: "https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb"
                    .to_owned(),
                base_urls: vec!["https://www.pixiv.net".to_owned()],
            },
        ];

        let report = build_report(
            curated,
            vec![],
            installed,
            repo_exts,
            vec![],
            Some(PathBuf::from("/tmp")),
            None,
        );

        let wolf = report
            .curated_results
            .iter()
            .find(|r| r.entry.slug == "nicelink22")
            .unwrap();
        assert_eq!(wolf.matches.len(), 1);
        assert!(wolf.matches[0].has_update);
        assert!(wolf.matches[0].domain_drifted);

        let pixiv = report
            .curated_results
            .iter()
            .find(|r| r.entry.slug == "pixivcomic")
            .unwrap();
        assert!(pixiv.supported_by_koharu_gallery);
        assert!(pixiv.matches.iter().any(|m| m.is_builtin_koharu));
        assert!(
            pixiv
                .matches
                .iter()
                .any(|m| m.pkg_name.as_deref()
                    == Some("eu.kanade.tachiyomi.extension.ja.pixivcomic"))
        );
        assert!(
            !pixiv
                .matches
                .iter()
                .any(|m| m.pkg_name.as_deref() == Some("eu.kanade.tachiyomi.extension.all.pixiv"))
        );
        assert_eq!(report.unlisted.len(), 1);
        assert_eq!(
            report.unlisted[0].extension.pkg_name.as_deref(),
            Some("eu.kanade.tachiyomi.extension.all.pixiv")
        );
    }

    #[test]
    fn loads_and_normalizes_anymex_configured_mihon_repos() {
        let dir = tempfile::tempdir().unwrap();
        fs_err::write(
            dir.path().join(ANYMEX_CONFIGURED_REPOS_FILE),
            r#"{
              "version": 1,
              "repos": [
                "https://github.com/keiyoushi/extensions/raw/repo/index.pb",
                "https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb",
                "https://github.com/Nyora-Manga/nyora-mihon"
              ]
            }"#,
        )
        .unwrap();

        let repos = load_anymex_configured_mihon_repos(dir.path());
        assert_eq!(
            repos,
            vec![
                "https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb".to_owned(),
                "https://raw.githubusercontent.com/Nyora-Manga/nyora-mihon/main/index.min.json"
                    .to_owned(),
            ]
        );
    }

    #[test]
    fn duplicate_installed_jars_prefer_highest_version() {
        let installed = vec![
            InstalledJarInfo {
                pkg: "eu.kanade.tachiyomi.extension.en.dragontea".to_owned(),
                name: "DragonTea".to_owned(),
                lang: "en".to_owned(),
                version: "1.6.60".to_owned(),
                jar_path: PathBuf::from("/tmp/dragontea-old.jar"),
            },
            InstalledJarInfo {
                pkg: "eu.kanade.tachiyomi.extension.en.dragontea".to_owned(),
                name: "DragonTea".to_owned(),
                lang: "en".to_owned(),
                version: "1.6.70".to_owned(),
                jar_path: PathBuf::from("/tmp/eu.kanade.tachiyomi.extension.en.dragontea.jar"),
            },
        ];
        let repo_exts = vec![RepoExtensionInfo {
            pkg: "eu.kanade.tachiyomi.extension.en.dragontea".to_owned(),
            name: "DragonTea".to_owned(),
            lang: "en".to_owned(),
            version: "1.6.70".to_owned(),
            icon_url: None,
            repo_url: "https://raw.githubusercontent.com/keiyoushi/extensions/repo/index.pb"
                .to_owned(),
            base_urls: vec!["https://dragontea.ink".to_owned()],
        }];

        let report = build_report(
            vec![],
            vec![],
            installed,
            repo_exts,
            vec![],
            Some(PathBuf::from("/tmp")),
            None,
        );
        assert!(report.updates.is_empty());
        assert_eq!(report.unlisted.len(), 1);
        assert_eq!(
            report.unlisted[0].extension.installed_version.as_deref(),
            Some("1.6.70")
        );
    }

    #[test]
    fn parses_additional_curated_sources() {
        let fmhy_non_en = r#"
# ► Chinese / 中文

## ▷ Manga

* [AC.QQ](https://ac.qq.com/) - Manga
* [DM5](https://www.dm5.com/), [2](https://tel.1kkk.com/) - Manga / Manhua

# ► Japanese / 日本語

## ▷ Reading / 読書

* 🌐 **[Rawmangaz](https://clarasguide.valeena.workers.dev/Guides/rawmangaz/)** - List of Raw Manga Sites
* [DLRaw](https://dlraw.app/), [2](https://manga-zip.my/), [3](https://manga-zip.is/) - Manga
* [Rawkuma](https://rawkuma.com/) - Manga
"#;
        let zh = parse_fmhy_section_markdown(
            fmhy_non_en,
            "Manga",
            CuratedSourceId::FmhyNonEnglishManga,
            false,
        );
        assert_eq!(zh.len(), 2);
        assert_eq!(zh[0].name, "AC.QQ");
        assert_eq!(zh[1].active_mirrors().len(), 1);

        let jp = parse_fmhy_section_markdown(
            fmhy_non_en,
            "Reading / 読書",
            CuratedSourceId::FmhyNonEnglishJapaneseReading,
            false,
        );
        assert_eq!(jp.len(), 2);
        assert_eq!(jp[0].name, "DLRaw");
        assert_eq!(jp[0].active_mirrors().len(), 2);

        let clara_html = r#"
<main>
  <h3 id="manga-zip-family">Manga-Zip Family</h3>
  <ul>
    <li><strong><a href="https://manga-zip.is">Manga-Zip.is</a></strong></li>
    <li><a href="https://manga-zip.info">Manga-Zip.info</a></li>
  </ul>
  <h3 id="individual-sites">Individual Sites</h3>
  <ul>
    <li><strong><a href="https://rawkuma.com">Rawkuma.com</a></strong></li>
  </ul>
  <h2 id="credits">Credits</h2>
  <ul><li><a href="https://notbyai.fyi">Not By AI</a></li></ul>
</main>
"#;
        let clara = parse_claras_guide_rawmangaz_html(clara_html);
        assert_eq!(clara.len(), 2);
        assert_eq!(clara[0].name, "Manga-Zip");
        assert_eq!(clara[0].active_mirrors().len(), 1);
        assert_eq!(clara[1].name, "Rawkuma.com");

        let wotaku_md = r#"
## Manga

== Online
| Websites | Library |
|----------|---------|
| [MangaDot](https://mangadot.net/) [:alt:](https://mangadot.to/) | ==l:mangadotnet== |
| [Comix](https://comix.li/) ==m:https://comix.name/== | ==l:comix== |

== Download
- [Nyaa](https://nyaa.si/)

== Legal
| Category | Websites | Payment |
| :--- | :--- | :--- |
| **Chapter** | [Manga Plus](https://mangaplus.shueisha.co.jp/) | :free: |

## Anime
"#;
        let wotaku = parse_wotaku_manga_markdown(wotaku_md);
        assert_eq!(wotaku.len(), 3);
        assert_eq!(wotaku[0].name, "MangaDot");
        assert_eq!(wotaku[0].active_mirrors().len(), 1);
        assert_eq!(wotaku[1].name, "Comix");
        assert_eq!(wotaku[1].active_mirrors().len(), 1);
        assert_eq!(wotaku[2].note.as_deref(), Some("Legal"));

        let justindex_html = r#"<script>self.__next_f.push([1,"{\"entries\":[{\"id\":815,\"slug\":\"mangaball\",\"name\":\"MangaBall\",\"host\":\"mangaball.com\",\"stamp\":\"1796099848\",\"category_slug\":\"manga\",\"official\":false,\"graveyard\":null},{\"id\":820,\"slug\":\"kagane\",\"name\":\"Kagane\",\"host\":\"kagane.moe\",\"stamp\":\"1797606160\",\"category_slug\":\"manga\",\"official\":false,\"graveyard\":null}],\"graveyard\":[{\"id\":877,\"slug\":\"bato-to\",\"name\":\"Bato.to\",\"host\":\"bato.to\",\"category_slug\":\"manga\",\"graveyard\":{\"date\":\"2026-01-18\"}}]}"])</script>"#;
        let justindex = parse_justindex_manga_html(justindex_html);
        assert_eq!(justindex.len(), 2);
        assert_eq!(justindex[0].primary_url, "https://mangaball.com");
        assert_eq!(
            justindex[0].icon_url.as_deref(),
            Some("https://justindex.cc/api/icon/mangaball?v=1796099848")
        );
        assert_eq!(justindex[1].primary_url, "https://kagane.moe");
    }
}

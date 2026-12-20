use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let line = text.lines().next().unwrap_or("").trim();
    (!line.is_empty()).then(|| line.to_owned())
}

fn env_or_git(name: &str, dir: &Path, args: &[&str]) -> String {
    println!("cargo:rerun-if-env-changed={name}");
    if let Ok(value) = env::var(name) {
        let trimmed = value.lines().next().unwrap_or("").trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    git(dir, args).unwrap_or_default()
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));

    if let Some(git_dir) = git(&manifest_dir, &["rev-parse", "--absolute-git-dir"]) {
        let git_dir = PathBuf::from(git_dir);
        println!("cargo:rerun-if-changed={}", git_dir.join("HEAD").display());
        println!(
            "cargo:rerun-if-changed={}",
            git_dir.join("packed-refs").display()
        );
        let index_path = git_dir.join("index");
        if index_path.exists() {
            println!("cargo:rerun-if-changed={}", index_path.display());
        }
        if let Some(symbolic) = git(&manifest_dir, &["symbolic-ref", "-q", "HEAD"]) {
            println!(
                "cargo:rerun-if-changed={}",
                git_dir.join(symbolic).display()
            );
        }
        let upstream_ref = git_dir.join("refs/remotes/upstream/main");
        if upstream_ref.exists() {
            println!("cargo:rerun-if-changed={}", upstream_ref.display());
        }
    }
    println!("cargo:rerun-if-env-changed=KOHARU_FORK_UPDATER_PUBKEY");

    let commit = env_or_git("KOHARU_GIT_COMMIT", &manifest_dir, &["rev-parse", "HEAD"]);
    let short_commit = if commit.len() >= 7 {
        commit[..7].to_owned()
    } else {
        git(&manifest_dir, &["rev-parse", "--short=7", "HEAD"]).unwrap_or_default()
    };

    let mut branch = env_or_git(
        "KOHARU_GIT_BRANCH",
        &manifest_dir,
        &["rev-parse", "--abbrev-ref", "HEAD"],
    );
    if branch == "HEAD" {
        branch = env::var("GITHUB_REF_NAME")
            .ok()
            .filter(|_| env::var("GITHUB_REF_TYPE").ok().as_deref() == Some("branch"))
            .unwrap_or_default();
    }

    let commit_date = env_or_git(
        "KOHARU_GIT_COMMIT_DATE",
        &manifest_dir,
        &["log", "-1", "--format=%cI"],
    );
    let commit_message = env_or_git(
        "KOHARU_GIT_COMMIT_MESSAGE",
        &manifest_dir,
        &["log", "-1", "--format=%s"],
    );
    let upstream_base = env_or_git(
        "KOHARU_UPSTREAM_BASE_COMMIT",
        &manifest_dir,
        &["merge-base", "HEAD", "upstream/main"],
    );
    println!("cargo:rerun-if-env-changed=KOHARU_GIT_DIRTY");
    let dirty = match env::var("KOHARU_GIT_DIRTY").ok().as_deref() {
        Some("true" | "1") => true,
        Some("false" | "0") => false,
        _ => git(
            &manifest_dir,
            &["status", "--porcelain", "--untracked-files=no"],
        )
        .is_some(),
    };
    let workspace_dir = env_or_git(
        "KOHARU_WORKSPACE_DIR",
        &manifest_dir,
        &["rev-parse", "--show-toplevel"],
    );
    let cef_version = read_workspace_cef_version(&manifest_dir).unwrap_or_default();
    let extensions_rev = read_workspace_extensions_rev(&manifest_dir).unwrap_or_default();

    println!("cargo:rustc-env=KOHARU_GIT_COMMIT={commit}");
    println!("cargo:rustc-env=KOHARU_GIT_SHORT_COMMIT={short_commit}");
    println!("cargo:rustc-env=KOHARU_GIT_BRANCH={branch}");
    println!("cargo:rustc-env=KOHARU_GIT_COMMIT_DATE={commit_date}");
    println!("cargo:rustc-env=KOHARU_GIT_COMMIT_MESSAGE={commit_message}");
    println!("cargo:rustc-env=KOHARU_UPSTREAM_BASE_COMMIT={upstream_base}");
    println!("cargo:rustc-env=KOHARU_GIT_DIRTY={dirty}");
    println!("cargo:rustc-env=KOHARU_WORKSPACE_DIR={workspace_dir}");
    println!("cargo:rustc-env=KOHARU_CEF_VERSION={cef_version}");
    println!("cargo:rustc-env=KOHARU_EXTENSIONS_REV={extensions_rev}");
}

fn read_workspace_cef_version(manifest_dir: &Path) -> Option<String> {
    let workspace_toml = manifest_dir.parent()?.parent()?.join("Cargo.toml");
    println!("cargo:rerun-if-changed={}", workspace_toml.display());
    let content = std::fs::read_to_string(&workspace_toml).ok()?;
    for line in content.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("cef") {
            continue;
        }
        let Some(after_key) = trimmed.strip_prefix("cef") else {
            continue;
        };
        if !after_key.starts_with([' ', '\t', '=']) {
            continue;
        }
        let Some(ver_idx) = trimmed.find("version") else {
            continue;
        };
        let rest = &trimmed[ver_idx + "version".len()..];
        let start = rest.find('"')? + 1;
        let end = rest[start..].find('"')? + start;
        let raw = rest[start..end].trim().trim_start_matches(['=', '^', '~']);
        if !raw.is_empty() {
            return Some(raw.to_owned());
        }
    }
    None
}

fn read_workspace_extensions_rev(manifest_dir: &Path) -> Option<String> {
    let workspace_toml = manifest_dir.parent()?.parent()?.join("Cargo.toml");
    let content = std::fs::read_to_string(&workspace_toml).ok()?;
    for line in content.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("koharu-extensions") {
            continue;
        }
        let rev_idx = trimmed.find("rev")?;
        let rest = &trimmed[rev_idx + "rev".len()..];
        let start = rest.find('"')? + 1;
        let end = rest[start..].find('"')? + start;
        let raw = rest[start..end].trim();
        if !raw.is_empty() {
            return Some(raw.to_owned());
        }
    }
    None
}

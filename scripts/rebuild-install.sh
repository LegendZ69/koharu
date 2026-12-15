#!/usr/bin/env bash
set -euo pipefail

# Ensure Homebrew, Cargo, and Bun toolchains are discoverable when invoked from
# a packaged macOS .app bundle with a minimal GUI PATH.
export PATH="/opt/homebrew/bin:/usr/local/bin:${HOME}/.cargo/bin:${HOME}/.bun/bin:${HOME}/.local/bin:${PATH:-/usr/bin:/bin:/usr/sbin:/sbin}"

usage() {
  cat <<'EOF'
Usage: scripts/rebuild-install.sh [options]

Always syncs the latest upstream/main commit & workspace version (unless
--no-sync is passed), regenerates IPC bindings, builds the macOS app bundle,
patches Info.plist with the workspace version and bundle metadata, ad-hoc
codesigns it, and installs it into /Applications.

Options:
  --no-sync             Skip fetching and merging upstream/main
  --allow-dirty         Allow building with uncommitted tracked changes
  --app-name <name>     Installed app name (default: Better Koharu GCP)
  --bundle-id <id>      CFBundleIdentifier (default: Koharu.Better.GCP)
  --install-dir <dir>   Install directory (default: /Applications)
  -h, --help            Show this help message
EOF
}

SYNC_UPSTREAM=1
ALLOW_DIRTY=0
APP_NAME="Better Koharu GCP"
BUNDLE_ID="Koharu.Better.GCP"
INSTALL_DIR="/Applications"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-sync)
      SYNC_UPSTREAM=0
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    --app-name)
      APP_NAME="$2"
      shift 2
      ;;
    --bundle-id)
      BUNDLE_ID="$2"
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script installs a macOS .app bundle and must be run on macOS." >&2
  exit 1
fi

is_dirty() {
  [[ -n "$(git status --porcelain --untracked-files=no)" ]]
}

if [[ "$SYNC_UPSTREAM" -eq 1 ]]; then
  if git remote get-url upstream >/dev/null 2>&1; then
    echo "==> Fetching upstream/main..."
    git fetch upstream --tags
    if ! git merge-base --is-ancestor upstream/main HEAD; then
      if is_dirty; then
        echo "Error: upstream/main has new commits, but tracked files have uncommitted changes." >&2
        echo "Commit or stash your changes first, or pass --no-sync." >&2
        exit 1
      fi
      echo "==> Merging latest upstream/main into $(git rev-parse --abbrev-ref HEAD)..."
      if ! git merge --no-edit upstream/main; then
        echo "Error: merge conflict while updating from upstream/main. Resolve conflicts and re-run." >&2
        exit 1
      fi
      echo "==> Syncing JavaScript dependencies..."
      bun install
    else
      echo "==> Already up to date with upstream/main ($(git rev-parse --short=7 upstream/main))."
    fi
  else
    echo "Warning: git remote 'upstream' not configured; skipping upstream sync." >&2
  fi
fi

if [[ "$ALLOW_DIRTY" -eq 0 ]] && is_dirty; then
  echo "Error: tracked files have uncommitted changes." >&2
  echo "Commit your changes first so build metadata embeds a clean commit, or pass --allow-dirty." >&2
  git status -sb >&2
  exit 1
fi

VERSION="$(awk '
  /^\[workspace\.package\]/ { in_ws = 1; next }
  /^\[/ { in_ws = 0 }
  in_ws && /^version[[:space:]]*=/ {
    gsub(/.*=[[:space:]]*"/, "")
    gsub(/".*/, "")
    print
    exit
  }
' "$REPO_ROOT/Cargo.toml")"

if [[ -z "$VERSION" ]]; then
  echo "Error: failed to extract workspace version from Cargo.toml" >&2
  exit 1
fi

COMMIT="$(git rev-parse HEAD)"
SHORT_COMMIT="$(git rev-parse --short=7 HEAD)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
COMMIT_DATE="$(git log -1 --format=%cI)"
COMMIT_MESSAGE="$(git log -1 --format=%s)"
UPSTREAM_BASE="$(git merge-base HEAD upstream/main 2>/dev/null || true)"
DIRTY_FLAG="false"
if is_dirty; then
  DIRTY_FLAG="true"
fi

echo "==> Building ${APP_NAME}"
echo "    Bundle ID:     ${BUNDLE_ID}"
echo "    Version:       ${VERSION}"
echo "    Commit:        ${SHORT_COMMIT} (${BRANCH}, dirty=${DIRTY_FLAG})"
if [[ -n "$UPSTREAM_BASE" ]]; then
  echo "    Upstream base: ${UPSTREAM_BASE:0:7}"
fi

export KOHARU_GIT_COMMIT="$COMMIT"
export KOHARU_GIT_BRANCH="$BRANCH"
export KOHARU_GIT_COMMIT_DATE="$COMMIT_DATE"
export KOHARU_GIT_COMMIT_MESSAGE="$COMMIT_MESSAGE"
export KOHARU_GIT_DIRTY="$DIRTY_FLAG"
export KOHARU_WORKSPACE_DIR="$REPO_ROOT"
if [[ -n "$UPSTREAM_BASE" ]]; then
  export KOHARU_UPSTREAM_BASE_COMMIT="$UPSTREAM_BASE"
fi

echo "==> Regenerating IPC bindings..."
cargo run -p koharu-desktop --bin ipc

BUILT_APP="$REPO_ROOT/target/release/bundle/macos/${APP_NAME}.app"
TAURI_BUILD_CONFIG="$(
  bun -e '
    const [productName, identifier] = process.argv.slice(1);
    console.log(JSON.stringify({
      productName,
      identifier,
      bundle: { createUpdaterArtifacts: false },
    }));
  ' "$APP_NAME" "$BUNDLE_ID"
)"

echo "==> Building macOS .app bundle..."
rm -rf "$REPO_ROOT/packages/koharu/.next" "$BUILT_APP"
cargo tauri build --bundles app --config "$TAURI_BUILD_CONFIG"

if [[ ! -d "$BUILT_APP" ]]; then
  echo "Error: expected built app bundle at $BUILT_APP" >&2
  exit 1
fi

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/koharu-install.XXXXXX")"
cleanup() {
  rm -rf "$STAGE_DIR"
}
trap cleanup EXIT

STAGED_APP="${STAGE_DIR}/${APP_NAME}.app"
echo "==> Staging ${APP_NAME}.app (v${VERSION})..."
ditto "$BUILT_APP" "$STAGED_APP"

PLIST="${STAGED_APP}/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleName ${APP_NAME}" "$PLIST"
if /usr/libexec/PlistBuddy -c "Print :CFBundleDisplayName" "$PLIST" >/dev/null 2>&1; then
  /usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName ${APP_NAME}" "$PLIST"
else
  /usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string ${APP_NAME}" "$PLIST"
fi
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier ${BUNDLE_ID}" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${VERSION}" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${VERSION}" "$PLIST"

echo "==> Ad-hoc codesigning ${APP_NAME}.app..."
codesign --force --deep --sign - "$STAGED_APP"
codesign --verify --deep --strict "$STAGED_APP"

DEST_APP="${INSTALL_DIR}/${APP_NAME}.app"
echo "==> Installing to ${DEST_APP}..."
rm -rf "$DEST_APP"
ditto "$STAGED_APP" "$DEST_APP"
xattr -dr com.apple.quarantine "$DEST_APP" 2>/dev/null || true

INSTALLED_VERSION="$(defaults read "${DEST_APP}/Contents/Info" CFBundleShortVersionString)"
INSTALLED_BUNDLE_ID="$(defaults read "${DEST_APP}/Contents/Info" CFBundleIdentifier)"
echo "==> Installed ${DEST_APP}"
echo "    CFBundleIdentifier:         ${INSTALLED_BUNDLE_ID}"
echo "    CFBundleShortVersionString: ${INSTALLED_VERSION}"
echo "    Commit:                     ${SHORT_COMMIT} (${BRANCH}, dirty=${DIRTY_FLAG})"

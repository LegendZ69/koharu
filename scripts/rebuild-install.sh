#!/usr/bin/env bash
set -euo pipefail

# Ensure Homebrew, Cargo, and Bun toolchains are discoverable when invoked from
# a packaged macOS .app bundle with a minimal GUI PATH.
export PATH="/opt/homebrew/bin:/usr/local/bin:${HOME}/.cargo/bin:${HOME}/.bun/bin:${HOME}/.local/bin:${PATH:-/usr/bin:/bin:/usr/sbin:/sbin}"

usage() {
  cat <<'EOF'
Usage: scripts/rebuild-install.sh [options]

Incrementally syncs upstream/main (unless --no-sync is passed), skips unchanged
IPC/frontend builds, compiles with the fast `local-release` profile (no DWARF
overhead, incremental enabled), and performs an APFS copy-on-write binary-only
update of the installed .app bundle when CEF & bundle metadata are unchanged.

Options:
  --no-sync                 Skip fetching and merging upstream/main
  --allow-dirty             Allow building with uncommitted tracked changes
  --full                    Force full frontend, IPC, and Tauri .app bundle rebuild
  --profile <name>          Cargo profile (default: local-release; CI uses release)
  --app-name <name>         Installed app name (default: Better Koharu)
  --bundle-id <id>          CFBundleIdentifier (default: Koharu.Better)
  --install-dir <dir>       Install directory (default: /Applications)
  --sign-identity <id>      macOS codesign identity or "-" for ad-hoc
                            (default: $KOHARU_CODESIGN_IDENTITY or auto-detected
                            local Code Signing cert so macOS Keychain keeps trust
                            across rebuilds)
  -h, --help                Show this help message
EOF
}

SYNC_UPSTREAM=1
ALLOW_DIRTY=0
FORCE_FULL=0
CARGO_PROFILE="local-release"
APP_NAME="Better Koharu"
BUNDLE_ID="Koharu.Better"
INSTALL_DIR="/Applications"
SIGN_IDENTITY="${KOHARU_CODESIGN_IDENTITY:-}"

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
    --full)
      FORCE_FULL=1
      shift
      ;;
    --profile)
      CARGO_PROFILE="$2"
      shift 2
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
    --sign-identity)
      SIGN_IDENTITY="$2"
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

# Resolve a stable macOS code-signing identity so the app's Designated
# Requirement binds to the certificate + CFBundleIdentifier instead of a
# per-build ad-hoc CDHash (which invalidates macOS Keychain "Always Allow"
# ACLs after every rebuild).
SIGN_IDENTITY_LABEL=""
resolve_codesign_identity() {
  local raw
  raw="$(security find-identity -v -p codesigning 2>/dev/null || true)"

  if [[ "$SIGN_IDENTITY" == "-" ]]; then
    SIGN_IDENTITY_LABEL="ad-hoc"
    return
  fi

  if [[ -n "$SIGN_IDENTITY" ]]; then
    # If the user passed a SHA-1 hash or certificate name, look up its label
    # when present in the keychain so authority comparisons stay exact.
    local matched
    matched="$(printf '%s\n' "$raw" | awk -v q="$SIGN_IDENTITY" '
      /^[[:space:]]*[0-9]+\)[[:space:]]+[0-9A-Fa-f]{40}[[:space:]]+"/ {
        hash = $2
        label = $0
        sub(/^[^"]*"/, "", label)
        sub(/"[^"]*$/, "", label)
        if (tolower(hash) == tolower(q) || label == q) {
          print hash "\t" label
          exit
        }
      }
    ')"
    if [[ -n "$matched" ]]; then
      SIGN_IDENTITY="${matched%%$'\t'*}"
      SIGN_IDENTITY_LABEL="${matched#*$'\t'}"
    else
      SIGN_IDENTITY_LABEL="$SIGN_IDENTITY"
    fi
    return
  fi

  local picked
  picked="$(printf '%s\n' "$raw" | awk '
    /^[[:space:]]*[0-9]+\)[[:space:]]+[0-9A-Fa-f]{40}[[:space:]]+"/ {
      hash = $2
      label = $0
      sub(/^[^"]*"/, "", label)
      sub(/"[^"]*$/, "", label)
      prio = 4
      if (index(label, "Better Koharu") > 0) prio = 1
      else if (index(label, "Developer ID Application:") > 0) prio = 2
      else if (index(label, "Apple Development:") > 0) prio = 3
      if (best_prio == 0 || prio < best_prio) {
        best_prio = prio
        best_hash = hash
        best_label = label
      }
    }
    END {
      if (best_prio > 0) print best_hash "\t" best_label
    }
  ')"

  if [[ -n "$picked" ]]; then
    SIGN_IDENTITY="${picked%%$'\t'*}"
    SIGN_IDENTITY_LABEL="${picked#*$'\t'}"
  else
    SIGN_IDENTITY="-"
    SIGN_IDENTITY_LABEL="ad-hoc"
  fi
}

resolve_codesign_identity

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

echo "==> Building ${APP_NAME} (profile=${CARGO_PROFILE})"
echo "    Bundle ID:     ${BUNDLE_ID}"
echo "    Version:       ${VERSION}"
echo "    Commit:        ${SHORT_COMMIT} (${BRANCH}, dirty=${DIRTY_FLAG})"
echo "    Codesign:      ${SIGN_IDENTITY_LABEL} (${SIGN_IDENTITY})"
if [[ "$SIGN_IDENTITY" == "-" ]]; then
  echo "    Warning:       No local Code Signing certificate found; ad-hoc signing changes CDHash on every rebuild and can re-trigger macOS Keychain prompts."
fi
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

mkdir -p "$REPO_ROOT/target"

# 1. Regenerate IPC bindings only when IPC-affecting Rust/TS inputs changed,
#    using the same Cargo profile to avoid maintaining a separate debug build.
IPC_HASH_FILE="$REPO_ROOT/target/.koharu-ipc.sha256"
IPC_HASH="$(
  {
    git rev-parse HEAD:crates/koharu-desktop/src 2>/dev/null || true
    git rev-parse HEAD:packages/ipc/src/protocol.ts 2>/dev/null || true
    git diff HEAD -- crates/koharu-desktop/src packages/ipc/src/protocol.ts 2>/dev/null || true
  } | shasum -a 256 | awk '{print $1}'
)"
if [[ "$FORCE_FULL" -eq 1 ]] \
  || [[ ! -f "$REPO_ROOT/packages/ipc/src/protocol.ts" ]] \
  || [[ ! -f "$IPC_HASH_FILE" ]] \
  || [[ "$(cat "$IPC_HASH_FILE" 2>/dev/null || true)" != "$IPC_HASH" ]]; then
  echo "==> Regenerating IPC bindings..."
  cargo run --profile "$CARGO_PROFILE" -p koharu-desktop --bin ipc
  printf '%s\n' "$IPC_HASH" > "$IPC_HASH_FILE"
else
  echo "==> IPC bindings up to date (skipping regeneration)."
fi

# 2. Build frontend UI incrementally (preserving Next.js `.next` cache), or skip
#    entirely when `packages/` and `bun.lock` are unchanged and `out/` exists.
FRONTEND_HASH_FILE="$REPO_ROOT/target/.koharu-frontend.sha256"
FRONTEND_HASH="$(
  {
    git rev-parse HEAD:packages 2>/dev/null || true
    git rev-parse HEAD:bun.lock 2>/dev/null || true
    git diff HEAD -- packages bun.lock 2>/dev/null || true
    git ls-files --others --exclude-standard -- packages 2>/dev/null | sort
  } | shasum -a 256 | awk '{print $1}'
)"
if [[ "$FORCE_FULL" -eq 1 ]] \
  || [[ ! -f "$REPO_ROOT/packages/koharu/out/index.html" ]] \
  || [[ ! -f "$FRONTEND_HASH_FILE" ]] \
  || [[ "$(cat "$FRONTEND_HASH_FILE" 2>/dev/null || true)" != "$FRONTEND_HASH" ]]; then
  if [[ "$FORCE_FULL" -eq 1 ]]; then
    rm -rf "$REPO_ROOT/packages/koharu/.next"
  fi
  echo "==> Building frontend UI..."
  bun run --filter @koharu/app build
  printf '%s\n' "$FRONTEND_HASH" > "$FRONTEND_HASH_FILE"
else
  echo "==> Frontend UI up to date (skipping Next.js rebuild)."
fi

# 3. Determine whether we can perform a fast APFS-clone binary-only update
#    (skips re-bundling and deep-resigning the 325 MB Chromium Embedded Framework).
CEF_LOCK_VERSION="$(awk '
  $0 == "name = \"cef\"" { found = 1; next }
  found && /^version = / {
    gsub(/^version = "/, "")
    gsub(/".*$/, "")
    print
    exit
  }
' "$REPO_ROOT/Cargo.lock")"
CEF_CHROMIUM_VER="${CEF_LOCK_VERSION#*+}"
TAURI_CEF_REV="$(grep -E '^tauri-runtime-cef[[:space:]]*=' "$REPO_ROOT/Cargo.toml" | head -n 1 || true)"
BUNDLE_FINGERPRINT="$(
  {
    printf '%s\n%s\n%s\n%s\n' "$APP_NAME" "$BUNDLE_ID" "$CEF_LOCK_VERSION" "$TAURI_CEF_REV"
    shasum -a 256 "$REPO_ROOT/crates/koharu/tauri.conf.json"
  } | shasum -a 256 | awk '{print $1}'
)"

DEST_APP="${INSTALL_DIR}/${APP_NAME}.app"
DEST_CEF_PLIST="${DEST_APP}/Contents/Frameworks/Chromium Embedded Framework.framework/Resources/Info"
DEST_FP_FILE="${DEST_APP}/Contents/Resources/.bundle-fingerprint"

CAN_FAST_BINARY_UPDATE=0
if [[ "$FORCE_FULL" -eq 0 ]] \
  && [[ -d "$DEST_APP" ]] \
  && [[ -f "${DEST_APP}/Contents/MacOS/koharu" ]] \
  && [[ -d "${DEST_APP}/Contents/Frameworks/Chromium Embedded Framework.framework" ]]; then
  if [[ -f "$DEST_FP_FILE" ]] && [[ "$(cat "$DEST_FP_FILE" 2>/dev/null || true)" == "$BUNDLE_FINGERPRINT" ]]; then
    CAN_FAST_BINARY_UPDATE=1
  elif [[ ! -f "$DEST_FP_FILE" ]] && [[ -n "$CEF_CHROMIUM_VER" ]]; then
    INSTALLED_CEF_VER="$(defaults read "$DEST_CEF_PLIST" CFBundleShortVersionString 2>/dev/null || true)"
    INSTALLED_BID="$(defaults read "${DEST_APP}/Contents/Info" CFBundleIdentifier 2>/dev/null || true)"
    if [[ "$INSTALLED_CEF_VER" == "${CEF_CHROMIUM_VER}"* ]] && [[ "$INSTALLED_BID" == "$BUNDLE_ID" ]]; then
      CAN_FAST_BINARY_UPDATE=1
    fi
  fi
fi

# Frontend is already freshly built (or verified up to date) above, so disable
# Tauri's `beforeBuildCommand` to avoid invoking Next.js twice.
TAURI_BUILD_CONFIG="$(
  bun -e '
    const [productName, identifier] = process.argv.slice(1);
    console.log(JSON.stringify({
      productName,
      identifier,
      build: { beforeBuildCommand: "" },
      bundle: { createUpdaterArtifacts: false },
    }));
  ' "$APP_NAME" "$BUNDLE_ID"
)"

# Stage on the same APFS volume as INSTALL_DIR when writable so `cp -cR` and
# atomic `renamex_np` swaps complete in milliseconds.
if [[ -w "$INSTALL_DIR" ]]; then
  STAGE_DIR="$(mktemp -d "${INSTALL_DIR}/.koharu-install.XXXXXX")"
else
  STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/koharu-install.XXXXXX")"
fi
cleanup() {
  rm -rf "$STAGE_DIR"
}
trap cleanup EXIT
STAGED_APP="${STAGE_DIR}/${APP_NAME}.app"

if [[ "$CAN_FAST_BINARY_UPDATE" -eq 1 ]]; then
  echo "==> Compiling Koharu binary (incremental ${CARGO_PROFILE})..."
  cargo tauri build --no-bundle --config "$TAURI_BUILD_CONFIG" -- --profile "$CARGO_PROFILE"

  BUILT_BIN="$REPO_ROOT/target/${CARGO_PROFILE}/koharu"
  if [[ ! -f "$BUILT_BIN" ]]; then
    echo "Error: expected built binary at $BUILT_BIN" >&2
    exit 1
  fi

  echo "==> Cloning installed app bundle via APFS and swapping binary..."
  if ! cp -cR "$DEST_APP" "$STAGED_APP" 2>/dev/null; then
    rm -rf "$STAGED_APP"
    ditto "$DEST_APP" "$STAGED_APP"
  fi
  rm -f "${STAGED_APP}/Contents/MacOS/koharu"
  cp -f "$BUILT_BIN" "${STAGED_APP}/Contents/MacOS/koharu"
  chmod +x "${STAGED_APP}/Contents/MacOS/koharu"
else
  BUILT_APP="$REPO_ROOT/target/${CARGO_PROFILE}/bundle/macos/${APP_NAME}.app"
  echo "==> Building full macOS .app bundle (${CARGO_PROFILE})..."
  rm -rf "$BUILT_APP"
  cargo tauri build --bundles app --config "$TAURI_BUILD_CONFIG" -- --profile "$CARGO_PROFILE"

  if [[ ! -d "$BUILT_APP" ]]; then
    echo "Error: expected built app bundle at $BUILT_APP" >&2
    exit 1
  fi

  echo "==> Staging ${APP_NAME}.app (v${VERSION})..."
  if ! cp -cR "$BUILT_APP" "$STAGED_APP" 2>/dev/null; then
    rm -rf "$STAGED_APP"
    ditto "$BUILT_APP" "$STAGED_APP"
  fi
fi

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

mkdir -p "${STAGED_APP}/Contents/Resources"
printf '%s\n' "$BUNDLE_FINGERPRINT" > "${STAGED_APP}/Contents/Resources/.bundle-fingerprint"

INSTALLED_AUTHORITY=""
if [[ -d "$DEST_APP" ]]; then
  INSTALLED_AUTHORITY="$(codesign -dvv "$DEST_APP" 2>&1 | sed -n 's/^Authority=//p' | head -n 1 || true)"
fi

NEED_DEEP_SIGN=1
if [[ "$CAN_FAST_BINARY_UPDATE" -eq 1 ]]; then
  if [[ "$SIGN_IDENTITY" == "-" && -z "$INSTALLED_AUTHORITY" ]]; then
    NEED_DEEP_SIGN=0
  elif [[ "$SIGN_IDENTITY" != "-" && "$INSTALLED_AUTHORITY" == "$SIGN_IDENTITY_LABEL" ]]; then
    NEED_DEEP_SIGN=0
  fi
fi

if [[ "$NEED_DEEP_SIGN" -eq 0 ]]; then
  echo "==> Codesigning updated binary (${SIGN_IDENTITY_LABEL})..."
  codesign --force --sign "$SIGN_IDENTITY" "${STAGED_APP}/Contents/MacOS/koharu"
  codesign --force --sign "$SIGN_IDENTITY" "$STAGED_APP"
else
  echo "==> Deep-codesigning ${APP_NAME}.app (${SIGN_IDENTITY_LABEL})..."
  codesign --force --deep --sign "$SIGN_IDENTITY" "$STAGED_APP"
  codesign --verify --deep --strict "$STAGED_APP"
fi

echo "==> Installing to ${DEST_APP}..."
SWAPPED=0
if [[ -e "$DEST_APP" ]]; then
  SWAP_RES="$(/usr/bin/osascript -l JavaScript -e 'function run(a){ObjC.import("stdio");return $.renamex_np(a[0],a[1],2)===0?"ok":"err";}' "$STAGED_APP" "$DEST_APP" 2>/dev/null || true)"
  if [[ "$SWAP_RES" == "ok" ]]; then
    SWAPPED=1
  fi
fi
if [[ "$SWAPPED" -eq 0 ]]; then
  BACKUP_APP="${STAGE_DIR}/previous.app"
  if [[ -e "$DEST_APP" ]]; then
    mv "$DEST_APP" "$BACKUP_APP"
  fi
  if ! mv "$STAGED_APP" "$DEST_APP"; then
    if [[ -e "$BACKUP_APP" ]]; then
      mv "$BACKUP_APP" "$DEST_APP" || true
    fi
    echo "Error: failed to move updated app bundle into ${DEST_APP}" >&2
    exit 1
  fi
fi

xattr -dr com.apple.quarantine "$DEST_APP" 2>/dev/null || true
touch "$DEST_APP" 2>/dev/null || true

INSTALLED_VERSION="$(defaults read "${DEST_APP}/Contents/Info" CFBundleShortVersionString)"
INSTALLED_BUNDLE_ID="$(defaults read "${DEST_APP}/Contents/Info" CFBundleIdentifier)"
echo "==> Installed ${DEST_APP} (fast_binary_update=${CAN_FAST_BINARY_UPDATE}, deep_sign=${NEED_DEEP_SIGN})"
echo "    CFBundleIdentifier:         ${INSTALLED_BUNDLE_ID}"
echo "    CFBundleShortVersionString: ${INSTALLED_VERSION}"
echo "    Codesign:                   ${SIGN_IDENTITY_LABEL}"
echo "    Commit:                     ${SHORT_COMMIT} (${BRANCH}, dirty=${DIRTY_FLAG})"

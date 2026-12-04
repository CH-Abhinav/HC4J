#!/usr/bin/env sh
# Standalone installer for hc4x CLI (Linux x86_64/aarch64 & macOS arm64/x86_64)
set -eu

HC4X_VERSION="${HC4X_VERSION:-latest}"
HC4X_INSTALL_DIR="${HC4X_INSTALL_DIR:-$HOME/.local/bin}"
HC4X_REPO="${HC4X_REPO:-CH-Abhinav/HC4X}"
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --dry-run|--print-url) DRY_RUN=1 ;;
    -h|--help)
      echo "Usage: install.sh [--dry-run] [--print-url]"
      echo "Env: HC4X_VERSION (default: latest), HC4X_INSTALL_DIR (default: \$HOME/.local/bin), HC4X_REPO (default: CH-Abhinav/HC4X)"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"

case "$OS_RAW" in
  Linux*)  OS="linux" ;;
  Darwin*) OS="macos" ;;
  *)
    echo "Unsupported OS: $OS_RAW" >&2
    exit 1
    ;;
esac

case "$ARCH_RAW" in
  x86_64|amd64)  ARCH="x86_64" ;;
  aarch64|arm64) ARCH="aarch64" ;;
  *)
    echo "Unsupported architecture: $ARCH_RAW" >&2
    exit 1
    ;;
esac

CLASSIFIER="${OS}-${ARCH}"

if [ "$HC4X_VERSION" = "latest" ]; then
  if [ "$DRY_RUN" = "1" ]; then
    TAG="v0.1.0"
  else
    API_URL="https://api.github.com/repos/${HC4X_REPO}/releases/latest"
    TAG="$(curl -fsSL "$API_URL" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
    if [ -z "$TAG" ]; then
      echo "Failed to resolve latest release tag from $API_URL" >&2
      exit 1
    fi
  fi
else
  case "$HC4X_VERSION" in
    v*) TAG="$HC4X_VERSION" ;;
    *)  TAG="v${HC4X_VERSION}" ;;
  esac
fi

ARCHIVE="hc4x-${TAG}-${CLASSIFIER}.tar.gz"
URL="https://github.com/${HC4X_REPO}/releases/download/${TAG}/${ARCHIVE}"
SHA_URL="${URL}.sha256"

if [ "$DRY_RUN" = "1" ]; then
  echo "classifier=${CLASSIFIER}"
  echo "tag=${TAG}"
  echo "archive_url=${URL}"
  echo "sha256_url=${SHA_URL}"
  echo "install_dir=${HC4X_INSTALL_DIR}"
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

echo "[hc4x] downloading ${URL}"
curl -fsSL "$URL" -o "${TMP_DIR}/${ARCHIVE}"
curl -fsSL "$SHA_URL" -o "${TMP_DIR}/${ARCHIVE}.sha256"

EXPECTED_SHA="$(awk '{print $1}' "${TMP_DIR}/${ARCHIVE}.sha256" | tr '[:upper:]' '[:lower:]')"
if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ARCHIVE}" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ARCHIVE}" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
else
  echo "Neither sha256sum nor shasum found to verify download" >&2
  exit 1
fi

if [ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]; then
  echo "SHA-256 verification failed: expected $EXPECTED_SHA, got $ACTUAL_SHA" >&2
  exit 1
fi

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
mkdir -p "$HC4X_INSTALL_DIR"
BIN_SRC="$(find "$TMP_DIR" -type f -name hc4x | head -n 1)"
if [ -z "$BIN_SRC" ]; then
  echo "Extracted archive did not contain 'hc4x' binary" >&2
  exit 1
fi
cp "$BIN_SRC" "${HC4X_INSTALL_DIR}/hc4x"
chmod +x "${HC4X_INSTALL_DIR}/hc4x"

echo "[hc4x] installed ${TAG} (${CLASSIFIER}) to ${HC4X_INSTALL_DIR}/hc4x"
case ":${PATH}:" in
  *":${HC4X_INSTALL_DIR}:"*) ;;
  *)
    echo "[hc4x] note: add '${HC4X_INSTALL_DIR}' to your PATH:"
    echo "  export PATH=\"${HC4X_INSTALL_DIR}:\$PATH\""
    ;;
esac

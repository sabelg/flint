#!/usr/bin/env bash
# Flint Engine v5 Global CLI Installer (`tools/install.sh`)
#
# Installs the global `flint` entrypoint onto PATH (`~/.local/bin/flint` by default)
# either from a local Flint git checkout (`--from-checkout <dir>`) or from a
# published GitHub Release SDK tarball (`--from-release <tag|latest>`).
set -euo pipefail

PREFIX="${FLINT_INSTALL_PREFIX:-${HOME}/.local}"
SDK_HOME="${FLINT_SDK_HOME:-${HOME}/.flint}"
REPO="${FLINT_GITHUB_REPO:-flint-engine/flint}"
MODE="auto"
CHECKOUT_DIR=""
RELEASE_TAG="latest"
DRY_RUN=0

usage() {
    cat <<'EOF'
Flint Engine v5 Global Installer

Usage:
  bash tools/install.sh [options]

Options:
  --from-checkout <dir>   Install `flint` wrapper pointing at a local Flint repo checkout
  --from-release <tag>    Download & verify a Linux or macOS SDK tarball (`latest` or e.g. `v5.0.0`)
  --prefix <dir>          Install prefix for `bin/flint` (default: ~/.local)
  --sdk-home <dir>        SDK extraction directory for release tarballs (default: ~/.flint)
  --repo <owner/name>     GitHub repo for release downloads (default: flint-engine/flint)
  --dry-run               Print planned actions without writing files
  -h, --help              Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-checkout)
            MODE="checkout"
            CHECKOUT_DIR="${2:-}"
            shift 2
            ;;
        --from-release)
            MODE="release"
            RELEASE_TAG="${2:-latest}"
            shift 2
            ;;
        --prefix)
            PREFIX="${2:-}"
            shift 2
            ;;
        --sdk-home)
            SDK_HOME="${2:-}"
            shift 2
            ;;
        --repo)
            REPO="${2:-}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[flint install] ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi

if [[ "$MODE" == "auto" ]]; then
    if [[ -n "$SCRIPT_DIR" && -f "${SCRIPT_DIR}/flint_cli.py" && -d "${SCRIPT_DIR}/../src/flint" ]]; then
        MODE="checkout"
        CHECKOUT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
    else
        MODE="release"
    fi
fi

BIN_DIR="${PREFIX}/bin"
FLINT_BIN="${BIN_DIR}/flint"

install_wrapper() {
    local sdk_root="$1"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[flint install] (dry-run) Would install wrapper: ${FLINT_BIN} -> ${sdk_root}/tools/flint_cli.py"
        return 0
    fi
    mkdir -p "$BIN_DIR"
    cat > "$FLINT_BIN" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export FLINT_SDK_ROOT="${sdk_root}"
exec python3 "${sdk_root}/tools/flint_cli.py" "\$@"
EOF
    chmod +x "$FLINT_BIN"
    echo "[flint install] Installed ${FLINT_BIN} -> ${sdk_root}"
    case ":${PATH}:" in
        *":${BIN_DIR}:"*) ;;
        *)
            echo "[flint install] Add to your shell profile to put 'flint' on PATH:"
            echo "  export PATH=\"${BIN_DIR}:\$PATH\""
            ;;
    esac
}

if [[ "$MODE" == "checkout" ]]; then
    if [[ -z "$CHECKOUT_DIR" ]]; then
        echo "[flint install] ERROR: --from-checkout requires a directory path." >&2
        exit 2
    fi
    SDK_ROOT="$(cd -- "$CHECKOUT_DIR" && pwd)"
    if [[ ! -f "${SDK_ROOT}/tools/flint_cli.py" || ! -d "${SDK_ROOT}/src/flint" ]]; then
        echo "[flint install] ERROR: ${SDK_ROOT} is not a valid Flint Engine checkout." >&2
        exit 1
    fi
    install_wrapper "$SDK_ROOT"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        "$FLINT_BIN" version
    fi
    exit 0
fi

# Release tarball download & SHA-256 verification
OS="${FLINT_INSTALL_OS_OVERRIDE:-$(uname -s)}"
ARCH="${FLINT_INSTALL_ARCH_OVERRIDE:-$(uname -m)}"
case "$OS" in
    Linux)
        SDK_OS="linux"
        case "$ARCH" in
            x86_64|amd64) SDK_ARCH="x86_64" ;;
            aarch64|arm64) SDK_ARCH="aarch64" ;;
            *)
                echo "[flint install] ERROR: Unsupported Linux CPU architecture: ${ARCH}" >&2
                exit 1
                ;;
        esac
        ;;
    Darwin)
        SDK_OS="darwin"
        case "$ARCH" in
            arm64|aarch64) SDK_ARCH="arm64" ;;
            *)
                echo "[flint install] ERROR: Unsupported macOS CPU architecture: ${ARCH} (Apple Silicon arm64 required)." >&2
                exit 1
                ;;
        esac
        ;;
    *)
        echo "[flint install] ERROR: Native SDK tarballs target Linux and macOS arm64 (detected: ${OS}). On Windows, download the Windows x86_64 release zip or use WSL2." >&2
        exit 1
        ;;
esac

if ! command -v curl >/dev/null 2>&1; then
    echo "[flint install] ERROR: curl is required to download release tarballs." >&2
    exit 1
fi

VER="${RELEASE_TAG#v}"
if [[ "$RELEASE_TAG" == "latest" ]]; then
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
    BASE_URL="https://github.com/${REPO}/releases/download/${RELEASE_TAG}"
fi
TARBALL_NAME="flint-sdk-${VER}-${SDK_OS}-${SDK_ARCH}.tar.gz"
TARBALL_URL="${BASE_URL}/${TARBALL_NAME}"
SUMS_URL="${BASE_URL}/SHA256SUMS.txt"
DEST_DIR="${SDK_HOME}/sdk/${VER}"

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[flint install] (dry-run) Would fetch ${TARBALL_URL}"
    echo "[flint install] (dry-run) Would verify checksum against ${SUMS_URL}"
    echo "[flint install] (dry-run) Would extract to ${DEST_DIR} and symlink ${FLINT_BIN}"
    exit 0
fi

TMP_DIR="$(mktemp -d -t flint-install-XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[flint install] Downloading ${TARBALL_URL} ..."
curl -fsSL "$TARBALL_URL" -o "${TMP_DIR}/${TARBALL_NAME}"
curl -fsSL "$SUMS_URL" -o "${TMP_DIR}/SHA256SUMS.txt"

if command -v sha256sum >/dev/null 2>&1; then
    (cd "$TMP_DIR" && grep " ${TARBALL_NAME}\$" SHA256SUMS.txt | sha256sum -c -)
elif command -v shasum >/dev/null 2>&1; then
    (cd "$TMP_DIR" && grep " ${TARBALL_NAME}\$" SHA256SUMS.txt | shasum -a 256 -c -)
else
    echo "[flint install] ERROR: Neither sha256sum nor shasum is available to verify ${TARBALL_NAME}." >&2
    exit 1
fi

mkdir -p "$DEST_DIR"
tar -xzf "${TMP_DIR}/${TARBALL_NAME}" -C "$DEST_DIR" --strip-components=1
install_wrapper "$DEST_DIR"

if ! command -v pixi >/dev/null 2>&1 && ! command -v mojo >/dev/null 2>&1; then
    echo "[flint install] Next step: install Pixi & Mojo 1.2:"
    echo "  curl -fsSL https://pixi.sh/install.sh | bash && (cd \"${DEST_DIR}\" && pixi install)"
fi
echo "[flint install] Run 'flint doctor --fix' to verify Vulkan ICD, inotify, and ACP agents."

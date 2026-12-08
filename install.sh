#!/usr/bin/env bash
# True 1-line installer for qwen4_fast + OpenCode (Linux CUDA + macOS Apple Silicon Metal):
#   curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash
set -euo pipefail

REPO_URL="${QWEN4_REPO_URL:-https://github.com/chenwainuo/qwen4_fast.git}"
INSTALL_DIR="${QWEN4_DIR:-${HOME}/qwen4_fast}"

echo ""
echo "=== qwen4_fast 1-Line Installer ==="

if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is required. Install git and re-run." >&2
  exit 1
fi

if [[ -d "${INSTALL_DIR}/.git" ]]; then
  echo "  Updating existing install in ${INSTALL_DIR}..."
  git -C "${INSTALL_DIR}" pull --ff-only -q 2>/dev/null || true
else
  echo "  Cloning qwen4_fast into ${INSTALL_DIR}..."
  git clone --depth 1 -q "${REPO_URL}" "${INSTALL_DIR}"
fi

cd "${INSTALL_DIR}"

# Reattach controlling terminal when invoked via `curl ... | bash` so interactive setup & OpenCode TUI work cleanly!
if [[ ! -t 0 ]] && [[ -r /dev/tty ]]; then
  exec bash deploy.sh --serve "$@" </dev/tty
else
  exec bash deploy.sh --serve "$@"
fi

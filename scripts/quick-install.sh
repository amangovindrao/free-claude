#!/bin/sh
set -eu

printf '\nFree Claude Code (Claude Liquid-Glass + NVIDIA Multi-Key Edition)\n'
printf 'Installing uv, Claude Code CLI, and this customized edition...\n\n'

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v git >/dev/null 2>&1; then
  printf 'Error: git is required to install from GitHub. Install git (e.g. xcode-select --install on macOS or sudo apt install git on Linux) and re-run.\n' >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  printf '[1/3] Installing uv...\n'
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
else
  printf '[1/3] uv is already installed.\n'
fi

if ! command -v uv >/dev/null 2>&1; then
  printf 'Error: uv was not found on PATH. Open a new shell and re-run.\n' >&2
  exit 1
fi

if ! command -v claude >/dev/null 2>&1; then
  printf '[2/3] Installing Claude Code CLI...\n'
  curl -fsSL https://claude.ai/install.sh | sh || \
    printf 'Warning: Could not auto-install Claude Code CLI. Install manually from https://claude.ai/install.sh\n' >&2
  export PATH="$HOME/.local/bin:$PATH"
else
  printf '[2/3] Claude Code CLI is already installed.\n'
fi

printf '[3/3] Installing Free Claude Code (amangovindrao/free-claude)...\n'
uv tool install --force "git+https://github.com/amangovindrao/free-claude.git"
uv tool update-shell >/dev/null 2>&1 || true

printf '\nInstallation complete!\n'
printf 'Next steps:\n'
printf '  1. Start server : fcc-server\n'
printf '  2. Add API keys : Open http://127.0.0.1:8082/admin -> NVIDIA NIM -> Configure -> Add key -> Save\n'
printf '  3. Start coding : fcc-claude\n\n'

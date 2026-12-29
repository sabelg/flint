#!/usr/bin/env bash
# Run the web workspace independently of the optional native editor.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export FLINT_PROJECT="${FLINT_PROJECT:-$HOME/DroneTerrain}"
export FLINT_REMOTE="${FLINT_REMOTE:-$HOME/.local/share/flint-remote}"
export FLINT_PORT="${FLINT_PORT:-8766}"
export FLINT_SOCKET=studio.sock
export PYTHONDONTWRITEBYTECODE=1
exec 8>"$FLINT_PROJECT/workspace.lock"
flock -n 8 || { echo "Workspace already open. Use the existing SSH tunnel."; exit 1; }
exec python3 bridge.py

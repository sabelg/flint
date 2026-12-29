#!/bin/bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$here/../.." && pwd)"
export FLINT_REMOTE="${FLINT_REMOTE:-$HOME/.local/share/flint-remote}"
export FLINT_PROJECT="${FLINT_PROJECT:-$HOME/DroneTerrain}"
export FLINT_STUDIO_QUALITY="${FLINT_STUDIO_QUALITY:-high}"
cd "$FLINT_REMOTE"
exec 9>run.lock
flock -n 9 || { echo "This Studio session is already open. Close the other SSH session first."; exit 1; }
session=$(mktemp -d "$PWD/session.XXXXXX")
cleanup() {
  trap - EXIT INT TERM HUP
  for p in "${server:-}" "${studio:-}" "${display_pid:-}"; do
    if [ -n "$p" ]; then kill "$p" 2>/dev/null || true; fi
  done
  wait || true
  rm -f "$FLINT_PROJECT/park.sock" "$session"/{auth,rfb}
  rmdir "$session" || true
}
trap cleanup EXIT
trap 'exit 0' INT TERM HUP
export XAUTHORITY="$session/auth" FLINT_BACKEND=x11 FLINT_WINDOWED=1
unset WAYLAND_DISPLAY
export DISPLAY=:98
touch "$XAUTHORITY"
xauth -f "$XAUTHORITY" add "$DISPLAY" . "$(mcookie)"
deps/usr/bin/Xtigervnc "$DISPLAY" -auth "$XAUTHORITY" -geometry 1920x1080 -depth 24 -nolisten tcp -localhost yes -rfbport -1 -rfbunixpath "$session/rfb" -SecurityTypes None -NeverShared -DisconnectClients -AcceptSetDesktopSize=0 -desktop 'Flint Studio' >park-display.log 2>&1 &
display_pid=$!
for i in {1..70}; do
  if [ -S "$session/rfb" ] && xdpyinfo >/dev/null 2>&1; then break; fi
  sleep 0.1
done
xdpyinfo >/dev/null 2>&1 || { cat park-display.log; exit 1; }
echo 'Virtual display ready.'
cd "$engine"
test -x build/flint-studio || { echo "Build Studio before starting the capture workspace."; exit 1; }
build/flint-studio --project "$FLINT_PROJECT" --panel assets > "$FLINT_REMOTE/park-studio.log" 2>&1 &
studio=$!
python3 "$here/bridge.py" "$session/rfb" &
server=$!
wait -n || { tail -10 "$FLINT_REMOTE/park-studio.log"; exit 1; }

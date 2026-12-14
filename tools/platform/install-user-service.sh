#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
envdir="${FLINT_ENV:-$HOME/.local/share/flint-platform-env}"
data="${FLINT_DATA:-$HOME/.local/share/flint-platform}"
bind="${FLINT_BIND:-127.0.0.1}"
port="${FLINT_PORT:-8463}"
if [[ "$bind" != 127.0.0.1 && "$bind" != "$(tailscale ip -4)" ]]; then
    echo 'Choose loopback or this host’s Tailscale address.' >&2
    exit 1
fi
umask 077
mkdir -p "$data" "$HOME/.config/systemd/user"
export FLINT_DATA="$data"
cd "$root"
if [[ ! -e "$data/operator.key" ]]; then
    "$envdir/bin/python" -m tools.platform.admin create-app operator "$data/operator.key"
fi
for role in api worker; do
    if [[ "$role" == api ]]; then
        launch="$envdir/bin/python -m uvicorn tools.platform.api:app --host $bind --port $port --no-proxy-headers --no-access-log --limit-concurrency 48"
        ram=1G
    else
        launch="$envdir/bin/python -m tools.platform.worker"
        ram="${FLINT_WORKER_MEMORY:-6G}"
    fi
    unit="$HOME/.config/systemd/user/flint-platform-$role.service"
    if [[ -e "$unit" ]] && ! grep -q 'Managed by Flint platform installer' "$unit"; then
        echo "Existing unmanaged unit $unit" >&2; exit 1
    fi
    cat > "$unit" <<UNIT
# Managed by Flint platform installer
[Unit]
Description=Flint private platform $role
After=network-online.target

[Service]
WorkingDirectory=$root
Environment="FLINT_DATA=$data"
Environment="FLINT_HOSTS=$bind,127.0.0.1,localhost"
Environment="FLINT_BRUSH=${FLINT_BRUSH:-}"
Environment="FLINT_COLMAP=${FLINT_COLMAP:-}"
Environment="FLINT_THREADS=${FLINT_THREADS:-2}"
Environment="FLINT_WORKERS=${FLINT_WORKERS:-1}"
EnvironmentFile=-%h/.config/flint-platform.env
ExecStart=$launch
Restart=on-failure
RestartSec=4
NoNewPrivileges=true
UMask=0077
CPUQuota=${FLINT_CPU_QUOTA:-200%}
MemoryMax=$ram
TasksMax=96
Nice=10
TimeoutStopSec=10

[Install]
WantedBy=default.target
UNIT
done
systemctl --user daemon-reload
systemctl --user enable flint-platform-api flint-platform-worker
systemctl --user restart flint-platform-api flint-platform-worker

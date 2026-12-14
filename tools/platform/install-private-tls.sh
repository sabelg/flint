#!/usr/bin/env bash
# Add an HTTPS listener on the host's existing tailnet address. The client trusts ca.crt.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
addr=$(tailscale ip -4)
dns=$(tailscale status --json | python3 -c 'import json,sys;print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')
dir="${FLINT_TLS_DIR:-$HOME/.local/share/flint-platform-tls}"
mkdir -p "$dir" "$HOME/.config/systemd/user"
if [[ ! -f "$dir/ca.crt" && ! -f "$dir/ca.key" ]]; then
  openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -subj "/CN=Flint private workspace CA" -days 1825 -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' -addext 'keyUsage=critical,keyCertSign,cRLSign' -keyout "$dir/ca.key" -out "$dir/ca.crt"
fi
if [[ ! -f "$dir/server.key" ]]; then
  openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$dir/server.key"
fi
openssl req -new -key "$dir/server.key" -subj "/CN=$dns" -out "$dir/server.csr"
printf 'subjectAltName=DNS:%s,IP:%s\nextendedKeyUsage=serverAuth\nkeyUsage=digitalSignature\nbasicConstraints=critical,CA:FALSE\n' "$dns" "$addr" > "$dir/server.ext"
openssl x509 -req -in "$dir/server.csr" -CA "$dir/ca.crt" -CAkey "$dir/ca.key" -CAcreateserial -days 365 -extfile "$dir/server.ext" -out "$dir/server.crt.new"
mv "$dir/server.crt.new" "$dir/server.crt"
unit="$HOME/.config/systemd/user/flint-platform-https.service"
if [[ -f "$unit" ]] && ! grep -q 'Managed by Flint' "$unit"; then exit 1; fi
# Reuse the API service's selected backends and store.
python3 - "$HOME/.config/systemd/user/flint-platform-api.service" "$unit" "$addr" "$dns" "$dir" <<'PY'
import sys
from pathlib import Path
src,dst,addr,dns,tls=sys.argv[1:]
lines=Path(src).read_text().splitlines()
for i,line in enumerate(lines):
    if line.startswith('Environment="FLINT_HOSTS='):
        lines[i]=line[:-1]+','+dns+'"'
    if line.startswith('ExecStart='):
        args=line.split();args[args.index('--host')+1]=addr;args[args.index('--port')+1]='8464'
        lines[i]=' '.join(args)+f' --ssl-keyfile "{tls}/server.key" --ssl-certfile "{tls}/server.crt"'
Path(dst).write_text('\n'.join(lines)+'\n')
PY
systemctl --user daemon-reload
systemctl --user enable flint-platform-https.service
systemctl --user restart flint-platform-https.service

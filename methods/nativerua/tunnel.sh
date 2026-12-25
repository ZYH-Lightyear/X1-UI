#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
port="${X1_NATIVERUA_VLLM_PORT:-18381}"
host="${X1_H20_HOST:-$(python3 -c 'import json;print(json.load(open("'"$root"'/configs/services.json"))["h20"]["ssh_host"])')}"
exec ssh -NT -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
  -L "127.0.0.1:${port}:127.0.0.1:${port}" "$host"

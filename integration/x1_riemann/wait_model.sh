#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
until curl --noproxy '*' --silent --max-time 3 --fail http://127.0.0.1:18380/health >/dev/null; do
  tmux has-session -t '=zyh-rr-serve' || { echo "Check runs/x1/serve.log"; exit 1; }
  sleep 4
done
bash runs/x1/h20.sh probe

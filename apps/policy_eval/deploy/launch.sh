#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if ! tmux has-session -t '=zyh-policy-lab' 2>/dev/null; then
  tmux new-session -d -s zyh-policy-lab -c "$PWD" "exec $(command -v python3) serve.py >server.log 2>&1"
fi
curl -fsS --retry 5 --retry-connrefused -o /dev/null http://127.0.0.1:18797/catalog.js
echo "H20 read-only archive: http://127.0.0.1:18797/"

#!/usr/bin/env bash
# Run from the H20 project in tmux after download and bootstrap have started.
set -eu
cd "$(dirname "$0")/../.."
gpu=0,1
for check in verified download; do
  while ! test -s "runs/x1/$check.exit"; do sleep 3; done
  if [[ "$(cat "runs/x1/$check.exit")" != 0 ]]; then
    echo "$check did not finish successfully"; exit 1
  fi
done
if ss -ltn | grep -q ':18380 '; then echo 'Port in use'; exit 1; fi
nvidia-smi -i "$gpu" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
exec bash runs/x1/h20.sh serve

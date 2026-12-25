#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(cd ../.. && pwd)"
host="${POLICY_HOST:-huoshanyun_h20}"
root="${POLICY_DIR:-/Knowin/agent_team/mnt/data/zyh/policy-eval}"
python="${POLICY_PYTHON:-$REPO/.venv/bin/python}"
node export.mjs --portable
"$python" deploy/web-assets.py
rsync -rt deploy/serve.py deploy/launch.sh "$host:$root/"
# Only transfer the assets referenced by this snapshot. Publish the index last.
node --input-type=module <<'JS' | rsync -rt --partial --files-from=- portable/ "$host:$root/site/"
import fs from 'node:fs'
const data = JSON.parse(fs.readFileSync('portable/catalog.js','utf8').split('window.archive = ')[1])
for (const r of data.runs) {
  for (const v of r.views) console.log(v.src)
}
JS
rsync -rt web-assets/ "$host:$root/site/"
ssh "$host" "cd '$root' && bash launch.sh"

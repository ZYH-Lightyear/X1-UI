#!/usr/bin/env bash
# Publish only the current catalog and its read-only video assets.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(cd ../.. && pwd)"
python="${POLICY_PYTHON:-$REPO/.venv/bin/python}"
node export.mjs --portable
"$python" deploy/web-assets.py
"$python" deploy/pages.py
cd pages
git add -- .nojekyll index.html app.js style.css catalog.js
node --input-type=module <<'JS' | git add --pathspec-from-file=-
import { readFileSync } from 'node:fs'
const data = JSON.parse(readFileSync('catalog.js','utf8').slice('window.archive = '.length))
for (const p of data.policies) console.log(p.art)
for (const r of data.runs) {
  console.log(r.poster)
  for (const v of r.views) console.log(v.src)
}
JS
if ! git diff --cached --quiet; then
  git commit -qm 'Update X1 policy evaluation recordings'
fi
git -c http.postBuffer=157286400 push origin main

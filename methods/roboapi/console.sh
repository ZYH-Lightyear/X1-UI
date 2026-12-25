#!/bin/sh
# Official RoboAPI console with the X1 evaluation loop. No Start/Home on launch.
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO=$(CDPATH= cd -- "$DIR/../.." && pwd)
PYTHON="${ROBOAPI_PYTHON:-$REPO/.venv/bin/python}"
: "${ROBOAPI_TOKEN_FILE:?Set ROBOAPI_TOKEN_FILE to a private API-key file outside this project}"
exec "$PYTHON" -m methods.roboapi.x1_console dual-console \
  --robot-client "${X1_ROBOT_CLIENT_URL:-http://127.0.0.1:18766}" \
  --base-url https://api.pokebot.com/v1 \
  --model poke-aurora-dual --robot yam \
  --token-file "$ROBOAPI_TOKEN_FILE" \
  --port "${ROBOAPI_CONSOLE_PORT:-8080}" \
  --policy-port "${ROBOAPI_POLICY_PORT:-8081}" \
  --data-dir "${ROBOAPI_CONSOLE_DIR:-$REPO/data/roboapi/runtime/console}"

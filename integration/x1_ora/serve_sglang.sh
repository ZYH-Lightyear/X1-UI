#!/usr/bin/env bash
# Run on huoshanyun_h20, alongside the existing Ora checkout and env.sh.
set -eu
cd "$(dirname "$0")"
source ./env.sh
export LD_LIBRARY_PATH="$CUDA_HOME/compat:${LD_LIBRARY_PATH:-}"
export NVIDIA_TF32_OVERRIDE=0
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export FLASHINFER_WORKSPACE_BASE="$P/cache/flashinfer"
exec bash serving/sglang/run.sh "$CKPT" "${1:-1}" "${2:-18372}" \
  --max-clients 2 --max-context-tokens 65536 --mem-fraction 0.45 --prefill-graph breakable

#!/usr/bin/env bash
# Run on huoshanyun_h20 in the prepared ora-x1 directory. Default to GPU 1.
set -e
cd "$(dirname "$0")"
source ./ref.sh
export CUDA_VISIBLE_DEVICES="${1:-1}"
exec "$V" -u "$P/hf_preview.py" "$CKPT" --port "${2:-18371}"

#!/usr/bin/env bash
# On H20: /mnt/data/zyh/NativeRUA/runs/x1/h20.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
here="$PWD/runs/x1"
project="$PWD/../Riemann-RUA"
py="$project/.venv/bin/python"
model=NativeRUA-9B-RoboDojo
ckpt="$PWD/checkpoints/$model"
port=18381
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HOME="$here/hf"
case "${1:-}" in
  download)
    export HF_HUB_ETAG_TIMEOUT=40 HF_HUB_DOWNLOAD_TIMEOUT=150
    exec ../rua_gym/.venv/bin/hf download "Good-Fellow/$model" --revision 596326ad2dbe179c24dcd9b832c58cea1c40ebab --local-dir "$ckpt"
    ;;
  verify)
    "$py" - "$ckpt" <<'PY'
from pathlib import Path
import hashlib, json, sys
meta=json.loads(Path('runs/x1/meta.json').read_text())
if meta['sha'] != '596326ad2dbe179c24dcd9b832c58cea1c40ebab':
    raise SystemExit('unexpected revision')
for item in meta['siblings']:
    path=Path(sys.argv[1])/item['rfilename']
    size=path.stat().st_size
    if size != item['size']:
        raise SystemExit(f'wrong size: {path}')
    if item.get('lfs'):
        digest=hashlib.sha256()
        expected=item['lfs']['sha256']
    else:
        digest=hashlib.sha1(f'blob {size}\0'.encode())
        expected=item['blobId']
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8<<20), b''):
            digest.update(block)
    if digest.hexdigest()!=expected:
        raise SystemExit(f'wrong digest: {path}')
    print('verified',path.name,size,expected,flush=True)
PY
    ;;
  serve)
    export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
    # Conda's libstdc++ lacks GLIBCXX_3.4.32 required by the host-compiled CUDA extensions.
    export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
    export NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 GLOO_SOCKET_IFNAME=lo
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
    export PATH="$project/.venv/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
    export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4
    export VLLM_CACHE_ROOT="$here/cache/vllm" XDG_CACHE_HOME="$here/cache" HF_HOME="$here/hf"
    export TRITON_CACHE_DIR="$here/cache/triton" TORCHINDUCTOR_CACHE_DIR="$here/cache/inductor"
    export TMPDIR=/tmp CUDA_CACHE_PATH="$here/cache/cuda"
    mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
    "$py" -c 'import torch,vllm;print(vllm.__version__,torch.__version__,torch.cuda.get_device_name(0))'
    exec "$py" -u -m vllm.entrypoints.cli.main serve "$ckpt" \
      --host 127.0.0.1 --port "$port" --served-model-name "$model" \
      --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-dtype auto \
      --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.225 --seed 0 --enforce-eager --max-num-batched-tokens 4096 \
      --limit-mm-per-prompt '{"image":16,"video":0}' \
      --mm-processor-kwargs '{"min_pixels":65536,"max_pixels":327680}' \
      --chat-template-content-format openai --no-enable-prefix-caching \
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --default-chat-template-kwargs '{"enable_thinking":true}'
    ;;
  *) echo "Usage: bash runs/x1/h20.sh download|verify|serve" >&2; exit 2 ;;
esac

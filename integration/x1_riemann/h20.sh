#!/usr/bin/env bash
# Copy this folder to <Riemann-RUA>/runs/x1 on huoshanyun_h20.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
project="$PWD"
model=Riemann-RUA-27B
ckpt="$project/checkpoints/$model"
rev=1274c2f9a678e8e8528a687b63132db5fcdd86d4
export PYTHONPATH="$project/policy/Riemann-RUA/runtime/src"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export UV_CACHE_DIR="$here/.cache" UV_HTTP_TIMEOUT=180
uv="$project/../.uv/bin/uv"
py="$project/.venv/bin/python"
observer="$project/../rua_gym/.venv/bin/python"
port=18380
case "${1:-check}" in
  check)
    git rev-parse HEAD
    "$observer" -m riemann_rua.cli check
    "$observer" - <<'PY'
import hashlib
from riemann_rua.harness.prompts import system_prompt
digest = hashlib.sha256(system_prompt('robodojo').encode()).hexdigest()
assert digest == '53d8f65e174e172212a8194682c480a6dc23f56304c14a1b26963c0bf4da062b'
print('Prompt SHA-256', digest)
PY
    "$observer" "$here/check_frames.py"
    nvidia-smi -i 0,1 --query-gpu=index,name,memory.free,utilization.gpu --format=csv
    ;;
  download)
    export HF_HOME="$here/hf"
    PATH="$(dirname "$observer"):$PATH" bash policy/Riemann-RUA/download_checkpoint.sh "$ckpt" "bolwang/$model" "$rev"
    (cd "$ckpt"; sha256sum -c "$here/SHA256SUMS")
    ;;
  install)
    test -x "$py" || "$uv" venv --python /root/miniconda3/bin/python "$project/.venv"
    if [[ -f "$here/wheels.json" && -f "$here/fetch_verified.py" ]]; then
      (cd "$here"; python fetch_verified.py)
      "$uv" pip install --python "$py" --no-index --find-links "$here/wheels" -r "$here/requirements-h20.txt"
    else
      "$uv" pip install --python "$py" --only-binary :all: -r "$here/requirements-h20.txt"
    fi
    "$uv" pip freeze --python "$py" > "$here/installed.txt"
    ;;
  serve)
    export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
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
      --tensor-parallel-size 2 --dtype bfloat16 --kv-cache-dtype auto \
      --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.255 --seed 0 --enforce-eager --max-num-batched-tokens 4096 \
      --limit-mm-per-prompt '{"image":16,"video":0}' \
      --mm-processor-kwargs '{"min_pixels":65536,"max_pixels":327680}' \
      --chat-template-content-format openai --no-enable-prefix-caching \
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --default-chat-template-kwargs '{"enable_thinking":true}'
    ;;
  probe)
    "$observer" - <<'PY'
import json, urllib.request
from riemann_rua.adapters.robodojo.xpl.session import _ROBODOJO_TOOLS as TOOLS
def call(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request('http://127.0.0.1:18380/v1/'+path, data=data, headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=180))
model = 'Riemann-RUA-27B'
assert model in [x['id'] for x in call('models')['data']]
msg = call('chat/completions', dict(model=model, messages=[dict(role='user',content="Call python with code robot.look('head') only.")],
    temperature=0, max_tokens=2048, tools=TOOLS, tool_choice='required'))['choices'][0]['message']
tool = msg['tool_calls'][0]['function']
assert tool['name']=='python' and isinstance(json.loads(tool['arguments'])['code'],str)
print('Tool call received, no code executed:',repr(tool))
PY
    ;;
  *) echo "Usage: bash runs/x1/h20.sh check|download|install|serve|probe" >&2; exit 2;;
esac

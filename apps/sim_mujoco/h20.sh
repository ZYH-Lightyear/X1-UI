#!/bin/bash
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
policy=${RIEMANN_SOURCE:-"$root/third_party/riemann-rua"}
export X1_SIM_PYTHON="${X1_SIM_PYTHON:-$here/sim-python.sh}"
export CUDA_VISIBLE_DEVICES="" X1_SIM_QEMU=1 TZ=Asia/Shanghai
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root:$root/src${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
  verify) exec "$X1_SIM_PYTHON" -B -u "$here/verify_alignment.py" ;;
  web) shift; exec "$X1_SIM_PYTHON" -B -u "$here/web_server.py" --port "${X1_H20_SIM_VIEWER_PORT:-18789}" "$@" ;;
  worker) shift; exec "$X1_SIM_PYTHON" -B -u "$here/sim_worker.py" "$@" ;;
  check|model) ;;
  *) echo "Usage: $0 web | verify | worker <run> | check | model '<task>'" >&2; exit 2 ;;
esac
cd "$policy"
export RIEMANN_RUA_API_BASE="${RIEMANN_RUA_API_BASE:-http://127.0.0.1:18380/v1}"
export PYTHONPATH="$root:$root/src:$policy/policy/Riemann-RUA/runtime/src"
exec "${X1_OBSERVER_PYTHON:-python3}" -Bu "$here/episode.py" "$@"

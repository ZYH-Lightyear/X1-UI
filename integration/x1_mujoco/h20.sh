#!/bin/bash
# X1-Sim and Riemann-RUA are sibling directories in the user's H20 workspace.
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
policy=${X1_RUA_HOME:-"$root/../Riemann-RUA"}
export X1_SIM_PYTHON="$here/sim-python.sh"
export CUDA_VISIBLE_DEVICES="" X1_SIM_QEMU=1 TZ=Asia/Shanghai
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-}" in
  verify) exec "$X1_SIM_PYTHON" -u "$here/verify_alignment.py" ;;
  web) shift; exec "$X1_SIM_PYTHON" -u "$here/web_server.py" --port 18789 "$@" ;;
  worker) shift; exec "$X1_SIM_PYTHON" -u "$here/sim_worker.py" "$@" ;;
  check|model) ;;
  *) echo "Usage: $0 web | verify | worker <run> | check | model '<task>'" >&2; exit 2 ;;
esac
cd "$policy"
export RIEMANN_RUA_API_BASE=http://127.0.0.1:18380/v1
export PYTHONPATH="$policy/runs/x1:$policy/policy/Riemann-RUA/runtime/src"
exec "$root/../rua_gym/.venv/bin/python" -Bu "$here/episode.py" "$@"

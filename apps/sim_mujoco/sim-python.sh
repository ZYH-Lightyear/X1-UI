#!/bin/bash
# Headless OSMesa Python launcher for H20 simulation workers.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
export X1_SIM_QEMU=1 MUJOCO_GL=osmesa LP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$root/packages/mesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export PYTHONPATH="$root:$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$root/.venv/bin/python" "$@"

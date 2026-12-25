#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
data_dir="${X1_SIM_DATA_DIR:-$root/data/sim_mujoco}"
offline_dir="$(cd "$data_dir/offline" && pwd -P)"
build_dir="$(mkdir -p "$data_dir/build" && cd "$data_dir/build" && pwd -P)"
if [ "${1:-}" = build ]; then
  args=(g++ -std=c++20 -O2 -I. /sim_src/plan.cpp -Wl,--allow-shlib-undefined -Llib/usr/app/lib/manipulation -l:libmanipulation_runtime.so.1 -o /sim_build/plan)
  mode=rw
else
  args=(/sim_build/plan)
  mode=ro
fi
docker run --rm -i --network none --cap-drop ALL --security-opt no-new-privileges --ulimit stack=67108864 --entrypoint /bin/sh \
  -v "$offline_dir":/study:ro -v "$here":/sim_src:ro -v "$build_dir":/sim_build:$mode -w /study \
  -v "$offline_dir/models":/usr/app/etc/manipulation/models:ro \
  -v "$offline_dir/robot_parameters.json":/fcali/manipulation/robot_parameters.json:ro \
  -v "$offline_dir/extrinsics.json":/fcali/manipulation/calibration/extrinsics.json:ro \
  docker.knowin.work/conan-cmake-cc:clang23-1.2.4 -c 'export LD_LIBRARY_PATH=/study/lib/usr/app/lib/manipulation:/study/lib/usr/app/lib:/study/lib/usr/hobot/lib:/study/lib/usr/lib/aarch64-linux-gnu; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; exec "$@"' sh "${args[@]}"

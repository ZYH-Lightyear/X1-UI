#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../work/diagnostics/rua-red-blue-225227/offline"
if [ "${1:-}" = build ]; then
  mkdir -p "$here/build"
  args=(g++ -std=c++20 -O2 -I. /sim/plan.cpp -Wl,--allow-shlib-undefined -Llib/usr/app/lib/manipulation -l:libmanipulation_runtime.so.1 -o /sim/build/plan)
  mode=rw
else
  args=(/sim/build/plan)
  mode=ro
fi
docker run --rm -i --network none --cap-drop ALL --security-opt no-new-privileges --ulimit stack=67108864 --entrypoint /bin/sh -v "$PWD":/study:ro -v "$here":/sim:$mode -w /study \
  -v "$PWD/models":/usr/app/etc/manipulation/models:ro \
  -v "$PWD/robot_parameters.json":/fcali/manipulation/robot_parameters.json:ro \
  -v "$PWD/extrinsics.json":/fcali/manipulation/calibration/extrinsics.json:ro \
  docker.knowin.work/conan-cmake-cc:clang23-1.2.4 -c 'export LD_LIBRARY_PATH=/study/lib/usr/app/lib/manipulation:/study/lib/usr/app/lib:/study/lib/usr/hobot/lib:/study/lib/usr/lib/aarch64-linux-gnu; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; exec "$@"' sh "${args[@]}"

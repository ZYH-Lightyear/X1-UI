#!/bin/bash
# Linux x86_64. Run only the archived Pure Planning library via userspace QEMU.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cd "$root/work/diagnostics/rua-red-blue-225227/offline"
rt="$here/build/arm-runtime"
libs="$PWD/lib/usr"
unset LD_PRELOAD LD_LIBRARY_PATH
ulimit -c 0
export KMP_AFFINITY=disabled KMP_TOPOLOGY_METHOD=flat
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$root/bin/qemu-aarch64" -L "$root/arm-root" -s 67108864 "$rt/ld-linux-aarch64.so.1" \
  --library-path "$libs/app/lib/manipulation:$libs/app/lib:$libs/hobot/lib:$libs/lib/aarch64-linux-gnu:$rt" "$here/build/plan"

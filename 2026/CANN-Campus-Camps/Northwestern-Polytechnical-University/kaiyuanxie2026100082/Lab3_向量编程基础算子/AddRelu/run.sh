#!/usr/bin/env bash
# Lab3: HiDevLab NPU 实测流程
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${ASCEND_HOME_PATH:?请先加载 CANN 环境变量}"
soc=Ascend910B3
mode=npu
while getopts 'r:v:' opt; do
    case "$opt" in
        r) mode=$OPTARG ;;
        v) soc=$OPTARG ;;
        *) exit 2 ;;
    esac
done
shift $((OPTIND - 1))
if [[ $mode != npu || $# != 0 ]]; then
    echo 'Usage: bash run.sh [-r npu] [-v Ascend910B3]' >&2
    exit 2
fi

python3 scripts/gen_data.py --dtype float32
# 每次使用独立的构建目录，保留之前的编译结果。
build_dir=$(mktemp -d "$PWD/build_run.XXXXXXXX")
echo "Build directory: $build_dir"
cmake -S . -B "$build_dir" -DSOC_VERSION="$soc" -DRUN_MODE=npu
cmake --build "$build_dir" -j1
"$build_dir/main"

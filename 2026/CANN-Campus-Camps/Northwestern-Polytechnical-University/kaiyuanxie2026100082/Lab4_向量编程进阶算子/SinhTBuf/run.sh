#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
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
python3 scripts/gen_data.py
build_dir=$(mktemp -d "$PWD/build_run.XXXXXXXX")
cmake -S . -B "$build_dir" -DSOC_VERSION="$soc" -DRUN_MODE=npu
cmake --build "$build_dir" -j1
"$build_dir/main"

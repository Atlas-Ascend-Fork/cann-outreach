#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: bash build.sh [build_directory]" >&2
    exit 2
fi

: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh before building}"

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_dir=${1:-"$project_dir/../Relu-build"}
jobs=${BUILD_JOBS:-8}

cmake -S "$project_dir" -B "$build_dir"
cmake --build "$build_dir" --target binary --parallel "$jobs"
cmake --build "$build_dir" --target package --parallel "$jobs"

#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-npu}"
if [[ $# -gt 0 ]]; then
    shift
fi
case "$mode" in
    cpu|npu) ;;
    *) printf '%s\n' 'Usage: bash build.sh [cpu|npu] [CMake options]' >&2; exit 2 ;;
esac

cmake -S "$project_dir" -B "$project_dir/build-$mode" -DRUN_MODE="$mode" "$@"
cmake --build "$project_dir/build-$mode" --parallel

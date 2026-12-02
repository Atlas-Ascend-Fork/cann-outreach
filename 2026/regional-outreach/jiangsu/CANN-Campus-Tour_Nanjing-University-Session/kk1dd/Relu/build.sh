#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="${1:-${project_dir}-build}"
cmake -S "$project_dir" -B "$build_dir" -DASCEND_COMPUTE_UNIT=ascend910b
cmake --build "$build_dir" --target binary --parallel "${JOBS:-4}"
cmake --build "$build_dir" --target package --parallel "${JOBS:-4}"

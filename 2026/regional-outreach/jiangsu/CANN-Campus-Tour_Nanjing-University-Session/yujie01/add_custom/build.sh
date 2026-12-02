#!/usr/bin/env bash
set -euo pipefail

source_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
build_dir="${1:-"$source_dir/../add_custom_build"}"
cmake -S "$source_dir" -B "$build_dir"
cmake --build "$build_dir" --target binary package --parallel "${JOBS:-4}"

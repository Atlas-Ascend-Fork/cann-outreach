#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="${project_dir}/build"

if ! command -v cmake >/dev/null 2>&1; then
    printf '%s\n' 'CMake is required. Load the CANN environment before building.' >&2
    exit 1
fi

cmake -S "${project_dir}" -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "${build_dir}" --target binary package --parallel
printf 'Build artifacts: %s\n' "${build_dir}"

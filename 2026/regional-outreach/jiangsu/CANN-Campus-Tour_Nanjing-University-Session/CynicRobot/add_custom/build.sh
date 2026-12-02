#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

if (( $# > 1 )); then
    printf 'Usage: %s [outside-build-directory]\n' "$0" >&2
    exit 2
fi

cann_dir=${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-}}
if [[ -z "$cann_dir" || ! -d "$cann_dir" ]]; then
    printf 'Source the CANN Toolkit set_env.sh or set ASCEND_CANN_PACKAGE_PATH.\n' >&2
    exit 2
fi

if (( $# == 1 )); then
    build_dir=$(realpath -m -- "$1")
else
    scratch_dir=$(realpath -m -- "${TMPDIR:-/tmp}")
    build_dir="$scratch_dir"
fi
case "$build_dir/" in
    "$project_dir/"*)
        printf 'Choose a build directory outside %s.\n' "$project_dir" >&2
        exit 2
        ;;
esac
if (( $# == 0 )); then
    build_dir=$(mktemp -d "$build_dir/add-custom-build.XXXXXX")
fi

cmake -S "$project_dir" -B "$build_dir" \
    -DASCEND_CANN_PACKAGE_PATH:PATH="$cann_dir" -DASCEND_COMPUTE_UNIT=ascend910b
cmake --build "$build_dir" --target binary package --parallel
printf 'Build output: %s\n' "$build_dir"

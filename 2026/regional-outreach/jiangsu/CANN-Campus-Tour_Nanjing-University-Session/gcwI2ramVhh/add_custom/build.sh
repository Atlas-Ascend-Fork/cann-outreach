#!/usr/bin/env bash
set -eo pipefail

if (( $# > 1 )); then
    printf 'Usage: bash build.sh [BUILD_DIR]\n' >&2
    exit 2
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -n "${CANN_ENV:-}" ]]; then
    if [[ ! -r "$CANN_ENV" ]]; then
        printf 'Cannot read CANN_ENV: %s\n' "$CANN_ENV" >&2
        exit 2
    fi
    source "$CANN_ENV"
fi
set -u

for required in bisheng cmake; do
    if ! command -v "$required" >/dev/null 2>&1; then
        printf 'Missing %s. Use a Linux host with CANN 8.5 and CMake; load the CANN set_env.sh first.\n' "$required" >&2
        exit 2
    fi
done

if (( $# == 1 )); then
    if [[ -z "$1" ]]; then
        printf 'BUILD_DIR must be a nonempty path.\n' >&2
        exit 2
    fi
    build_dir="$(realpath -m -- "$1")"
else
    build_dir="$(mktemp -d "${TMPDIR:-/tmp}/cann-add-custom.XXXXXXXX")"
    build_dir="$(realpath -- "$build_dir")"
fi
case "$build_dir/" in
    "$project_dir/"*)
        printf 'Choose a build directory outside the source tree.\n' >&2
        exit 2
        ;;
esac

cmake -S "$project_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --parallel
printf 'Executable: %s/bin/add_custom_demo\n' "$build_dir"

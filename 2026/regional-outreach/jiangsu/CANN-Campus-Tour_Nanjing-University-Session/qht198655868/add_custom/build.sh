#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$root/../build-add-custom}"
cmake -S "$root" -B "$out"
cmake --build "$out" --target package_op

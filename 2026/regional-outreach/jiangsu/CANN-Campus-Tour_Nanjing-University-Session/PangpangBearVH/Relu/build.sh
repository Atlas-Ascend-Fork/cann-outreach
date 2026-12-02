#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d "${TMPDIR:-/tmp}/cann-relu.XXXXXXXX")
echo "构建目录: $out"
cmake -S "$root" -B "$out"
cmake --build "$out" --target relu_package

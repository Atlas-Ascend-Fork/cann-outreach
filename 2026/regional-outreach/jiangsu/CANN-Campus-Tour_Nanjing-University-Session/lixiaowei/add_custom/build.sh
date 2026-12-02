#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
soc="${SOC:-ascend910B1}"
build_dir="${BUILD_DIR:-$(mktemp -d)}"
echo "Build directory: $build_dir"
cmake -S "$src" -B "$build_dir" -DSOC="$soc"
cmake --build "$build_dir" --target package_op

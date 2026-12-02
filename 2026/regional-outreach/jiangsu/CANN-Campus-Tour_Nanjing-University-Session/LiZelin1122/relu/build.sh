#!/usr/bin/env bash
# Relu算子编译入口（委托给 scripts/build.sh）
set -euo pipefail
exec bash "$(dirname "$0")/scripts/build.sh" "$@"

#!/usr/bin/env bash
# 编译入口脚本（等价于 scripts/build_op.sh）
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
exec "${SCRIPT_DIR}/scripts/build_op.sh" "$@"

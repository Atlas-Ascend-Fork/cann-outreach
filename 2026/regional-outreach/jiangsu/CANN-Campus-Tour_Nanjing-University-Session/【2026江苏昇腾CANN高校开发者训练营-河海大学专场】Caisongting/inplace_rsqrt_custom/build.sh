#!/bin/bash
#
# build.sh — inplace_rsqrt 原位算子编译入口
#
# 实际编译逻辑位于 scripts/build_kernel.sh（ccec 编译脚本）。
#
# 用法：
#   ./build.sh                      # 默认编译到 Ascend910B1
#   DEVICE=Ascend310P3 ./build.sh   # 310B 平台
#
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
bash "${SCRIPT_DIR}/scripts/build_kernel.sh"

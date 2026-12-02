#!/bin/bash
# ---------------------------------------------------------------------------
# gcd123 NPU 侧编译：封装 build.sh 主流程（定位 CANN -> CMake -> 编译）
# 用法：
#   bash scripts/build_npu.sh                              # 默认 SoC
#   bash scripts/build_npu.sh Ascend310P3                  # 指定 SoC 型号
# ---------------------------------------------------------------------------
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SOC_VERSION="${1:-Ascend910B1}"

exec bash "${PROJECT_DIR}/build.sh" --soc-version="${SOC_VERSION}"

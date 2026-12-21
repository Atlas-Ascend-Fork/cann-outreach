#!/bin/bash
# Relu 自定义算子编译入口脚本
# 用法: ./build.sh [soc]   其中 [soc] 为 AI 处理器系列（如 Ascend910B），
#                          缺省读取 ASCEND_SOC_SERIES / ASCEND_COMPUTE_UNIT 环境变量
set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
exec "${SCRIPT_DIR}/scripts/opbuild.sh" "$@"

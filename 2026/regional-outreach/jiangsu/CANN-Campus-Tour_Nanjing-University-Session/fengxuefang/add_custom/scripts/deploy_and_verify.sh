#!/usr/bin/env bash
# add_custom 算子部署与快速验证辅助脚本
# 用法: ./scripts/deploy_and_verify.sh
# 说明: 假定 build.sh 已生成算子包 build_out/*.zip 或自定义算子目录

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${ROOT_DIR}/build_out"

if [ -z "${ASCEND_OPP_PATH}" ] && [ -d "${BUILD_DIR}" ]; then
    echo "[INFO] 使用本地构建产物目录: ${BUILD_DIR}"
    export ASCEND_CUSTOM_OPP_PATH="${BUILD_DIR}"
fi

echo "[INFO] 步骤 1/2: 确认算子包存在"
ls -l "${BUILD_DIR}" || echo "[WARN] 未找到构建产物，请先执行 ./build.sh"

echo "[INFO] 步骤 2/2: 执行结果验证（需已部署算子并配置 ACL 环境）"
python3 "${SCRIPT_DIR}/verify_add_custom.py" --n2 8 --n1 8192

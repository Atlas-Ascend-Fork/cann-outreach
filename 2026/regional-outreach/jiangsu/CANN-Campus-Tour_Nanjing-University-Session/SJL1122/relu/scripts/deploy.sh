#!/bin/bash
# deploy.sh — 一次性完成 Relu 算子的编译与安装
# 用法：bash deploy.sh [SOC_VERSION]
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

SOC_VERSION=${1:-ascend910b1}
export SOC_VERSION

echo "[INFO] ====== 第一步：编译算子 ======"
bash "${SCRIPT_DIR}/build.sh"

echo "[INFO] ====== 第二步：安装算子 ======"
bash "${SCRIPT_DIR}/install.sh"

echo "[INFO] ====== 部署完成 ======"

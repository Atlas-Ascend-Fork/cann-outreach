#!/usr/bin/env bash
# ============================================================================
# clean.sh —— 清理 add_custom 工程的构建 / 部署产物
#
# 删除 build/（CMake 编译产物、.run 算子包、验证可执行文件）与
# deploy/（算子包解压目录），使工程恢复到只包含源码的状态。
# ============================================================================
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT_DIR}"

echo "[clean] 清理 build/ 与 deploy/ 产物 ..."
rm -rf build deploy

echo "[clean] 完成。当前工程目录："
ls -1

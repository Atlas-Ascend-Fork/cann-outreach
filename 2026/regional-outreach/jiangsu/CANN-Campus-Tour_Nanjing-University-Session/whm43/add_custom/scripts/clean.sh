#!/bin/bash
# 辅助脚本：清理编译产物，保持交付目录整洁
set -e

BUILD_DIR=${CMAKE_BUILD_DIR:-build}
if [ -d "${BUILD_DIR}" ]; then
    rm -rf "${BUILD_DIR}"
    echo "[OK] 已删除 ${BUILD_DIR}/"
else
    echo "[INFO] ${BUILD_DIR}/ 不存在，无需清理。"
fi

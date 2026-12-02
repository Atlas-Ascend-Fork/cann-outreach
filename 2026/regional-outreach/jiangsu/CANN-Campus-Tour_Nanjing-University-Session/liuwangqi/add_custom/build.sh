#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# add_custom 算子构建入口
#
# 用法：
#   source <CANN路径>/set_env.sh   # 先加载 CANN 环境
#   bash build.sh

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build"

# 1. 环境检查
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未设置 ASCEND_HOME_PATH 环境变量，请先执行 CANN 的 set_env.sh"
    echo "        示例: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] ASCEND_HOME_PATH 路径不存在: ${ASCEND_HOME_PATH}"
    exit 1
fi
echo "[INFO] CANN 路径: ${ASCEND_HOME_PATH}"

# 2. 配置并编译
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${PROJECT_ROOT}" -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}"
make -j"$(nproc 2>/dev/null || echo 4)"

# 3. 展示构建产物
echo ""
echo "================ 构建产物 ================"
find "${BUILD_DIR}" -maxdepth 2 \( -name "*.so" -o -name "*.o" -o -name "*.pb" \) | sort
echo "=========================================="
echo "[INFO] 构建完成"

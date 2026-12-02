#!/bin/bash
# ============================================================
# AddCustom 算子编译入口脚本
#
# 用法:
#   ./build.sh                  # 使用默认目标 (ascend910b) 编译
#   ./build.sh ascend910b       # 指定 AI 处理器系列编译
#
# 环境变量:
#   CANN_INSTALL_PATH  CANN 安装路径 (默认 /usr/local/Ascend/ascend-toolkit/latest)
#   CMAKE_BUILD_DIR    编译输出目录 (默认 build)
# ============================================================

set -e

# 1. 加载 CANN 环境
CANN_INSTALL_PATH=${CANN_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
if [ ! -f "${CANN_INSTALL_PATH}/set_env.sh" ]; then
    echo "[ERROR] 未在 ${CANN_INSTALL_PATH} 下找到 set_env.sh。"
    echo "        请设置 CANN_INSTALL_PATH 为正确的 CANN 安装路径。"
    exit 1
fi
source "${CANN_INSTALL_PATH}/set_env.sh"

# 2. 构建目标（AI 处理器系列）
SOC_SERIES=${1:-ascend910b}

# 3. 配置并编译
BUILD_DIR=${CMAKE_BUILD_DIR:-build}
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. -DASCEND_SOC_SERIES="${SOC_SERIES}"
make -j"$(nproc)"

echo "[OK] AddCustom 算子编译完成，产物位于: ${BUILD_DIR}/"

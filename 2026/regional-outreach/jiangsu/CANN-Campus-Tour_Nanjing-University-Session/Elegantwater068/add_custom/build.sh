#!/bin/bash
# =============================================================================
# build.sh
# add_custom 算子工程构建入口
#
# 功能：
#   1. 检查并加载 CANN 环境
#   2. 获取目标 SoC 名称
#   3. 通过 CMake 配置并编译 Host 库与 Kernel 目标文件
#   4. 调用 install.sh 打包安装算子
#
# 用法：
#   ./build.sh          # 正常构建
#   ./build.sh clean    # 清理构建目录
# =============================================================================

set -e

# 进入工程根目录
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT_DIR}"

# ---- 1. 清理模式 ---------------------------------------------------------
if [ "${1}" == "clean" ]; then
    rm -rf build
    echo "[INFO] 已清理构建目录 build/"
    exit 0
fi

# ---- 2. 加载 CANN 环境 ---------------------------------------------------
if [ -z "${CANN_PACKAGE_PATH}" ]; then
    # 尝试从常见路径 source set_env.sh
    for CANDIDATE in \
        "/usr/local/Ascend/ascend-toolkit/latest" \
        "${ASCEND_HOME}" \
        "/usr/local/Ascend/ascend-toolkit/8.x"; do
        if [ -n "${CANDIDATE}" ] && [ -f "${CANDIDATE}/set_env.sh" ]; then
            # shellcheck disable=SC1090
            source "${CANDIDATE}/set_env.sh"
            break
        fi
    done
fi

if [ -z "${CANN_PACKAGE_PATH}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[ERROR] 未找到 CANN 环境，请安装 CANN 并设置 CANN_PACKAGE_PATH / ASCEND_TOOLKIT_HOME"
    exit 1
fi
echo "[INFO] CANN_PACKAGE_PATH=${CANN_PACKAGE_PATH}"

# ---- 3. 获取目标 SoC 名称 ------------------------------------------------
ASCEND_SOC_NAME="$(bash scripts/get_soc_name.sh)"
echo "[INFO] 目标 SoC: ${ASCEND_SOC_NAME}"

# ---- 4. CMake 配置 -------------------------------------------------------
BUILD_DIR="build"
mkdir -p "${BUILD_DIR}"

(
    cd "${BUILD_DIR}"
    cmake .. -DASCEND_SOC_NAME="${ASCEND_SOC_NAME}"
)

# ---- 5. 编译 -------------------------------------------------------------
# 使用全部可用 CPU 核心并行编译
CPU_CORES="$(nproc 2>/dev/null || echo 4)"
make -C "${BUILD_DIR}" -j"${CPU_CORES}"

# ---- 6. 安装算子包 -------------------------------------------------------
bash scripts/install.sh

echo "[INFO] 构建完成，产物位于 ${BUILD_DIR}"

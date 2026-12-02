#!/bin/bash
# =============================================================================
# build.sh —— Relu 算子构建入口
#
# 用法：
#   bash build.sh              仅编译（产物在 build_out/）
#   bash build.sh package      编译 + 安装目录树 + 打自解压 .run 安装包
#   bash build.sh clean        清理 build_out/
#
# 可选环境变量：
#   ASCEND_HOME_PATH   CANN 安装根目录（未设置时自动尝试默认路径并 source setenv.bash）
#   SOC_VERSION        目标 SoC，默认 ascend910b
# =============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build_out"
ACTION="${1:-build}"
SOC_VERSION="${SOC_VERSION:-ascend910b}"
NPROC=$(nproc 2>/dev/null || echo 8)

# -----------------------------------------------------------------------------
# 0. 清理
# -----------------------------------------------------------------------------
if [ "${ACTION}" = "clean" ]; then
    rm -rf "${BUILD_DIR}"
    echo "[Relu] 已清理 ${BUILD_DIR}"
    exit 0
fi

# -----------------------------------------------------------------------------
# 1. 环境准备：CANN
# -----------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash ]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 环境，请先执行："
    echo "        source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash"
    echo "        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

echo "[Relu] CANN        : ${ASCEND_HOME_PATH}"
echo "[Relu] SOC_VERSION : ${SOC_VERSION}"
echo "[Relu] BUILD_DIR   : ${BUILD_DIR}"

# -----------------------------------------------------------------------------
# 2. CMake 配置
# -----------------------------------------------------------------------------
mkdir -p "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
      -DASCEND_COMPUTE_UNIT="${SOC_VERSION}"

# -----------------------------------------------------------------------------
# 3. 编译（Host 侧库 + Kernel 侧二进制）
# -----------------------------------------------------------------------------
cmake --build "${BUILD_DIR}" -j"${NPROC}"

echo "[Relu] 编译完成，产物目录：${BUILD_DIR}"

if [ "${ACTION}" = "package" ]; then
    # -------------------------------------------------------------------------
    # 4. 安装目录树 + 打包 .run（包名由 CMake 生成，默认 custom_opp_relu）
    # -------------------------------------------------------------------------
    RUN_NAME=$(tr -d '\r\n' < "${BUILD_DIR}/package_run_name.txt" 2>/dev/null || echo custom_opp_relu)
    RUN_NAME=${RUN_NAME:-custom_opp_relu}

    cmake --install "${BUILD_DIR}" --prefix "${BUILD_DIR}/out"
    bash "${SCRIPT_DIR}/scripts/pack_run.sh" "${BUILD_DIR}/out" "${BUILD_DIR}" "${RUN_NAME}"

    RUN_FILE="${BUILD_DIR}/${RUN_NAME}.run"
    if [ -f "${RUN_FILE}" ]; then
        echo "[Relu] 安装包：${RUN_FILE}"
        echo "[Relu] 安装命令：./${RUN_NAME}.run"
    else
        echo "[ERROR] 安装包生成失败"
        exit 1
    fi
fi

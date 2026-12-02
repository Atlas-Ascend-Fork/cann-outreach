#!/usr/bin/env bash
# =============================================================================
# InplaceRsqrt 算子构建入口
#
# 用法:
#   bash build.sh
#
# 可选环境变量:
#   ASCEND_TOOLKIT_HOME  CANN toolkit 根目录
#                        (默认 /usr/local/Ascend/ascend-toolkit/latest)
#   BUILD_DIR            构建目录 (默认 ./build)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# ---------------------------------------------------------------------------
# 1. CANN toolkit 路径
# ---------------------------------------------------------------------------
: "${ASCEND_TOOLKIT_HOME:=/usr/local/Ascend/ascend-toolkit/latest}"
if [ ! -d "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[ERROR] ASCEND_TOOLKIT_HOME 不存在: ${ASCEND_TOOLKIT_HOME}" >&2
    echo "        请设置 ASCEND_TOOLKIT_HOME 指向已安装的 CANN toolkit。" >&2
    exit 1
fi
echo "[INFO] ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}"

# ---------------------------------------------------------------------------
# 2. 加载 CANN 环境（若 toolkit 自带 set_env.sh）
# ---------------------------------------------------------------------------
if [ -f "${ASCEND_TOOLKIT_HOME}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_TOOLKIT_HOME}/set_env.sh" || echo "[WARN] source set_env.sh 失败，继续。"
fi
if [ -f "${SCRIPT_DIR}/scripts/setup_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/scripts/setup_env.sh" || true
fi

# ---------------------------------------------------------------------------
# 3. CMake 构建（Host 侧：Tiling 库 + 图算子注册库）
# ---------------------------------------------------------------------------
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
mkdir -p "${BUILD_DIR}"
NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME}"
cmake --build "${BUILD_DIR}" -j "${NPROC}"

# ---------------------------------------------------------------------------
# 4. 编译 AscendC Kernel（NPU 工具链）
# ---------------------------------------------------------------------------
NPU_COMPILER="${ASCEND_TOOLKIT_HOME}/tools/npu-compiler/bin/npu-compiler"
KERNEL_SRC="${SCRIPT_DIR}/op_kernel/src/inplace_rsqrt_kernel.cpp"
KERNEL_INC="${SCRIPT_DIR}/op_kernel/src"
KERNEL_OUT="${BUILD_DIR}/op_packages/inplace_rsqrt.o"
mkdir -p "$(dirname "${KERNEL_OUT}")"

if [ -f "${KERNEL_OUT}" ]; then
    echo "[INFO] kernel 产物已存在（由 CMake 构建）: ${KERNEL_OUT}"
elif [ -x "${NPU_COMPILER}" ]; then
    echo "[INFO] 使用 NPU 工具链编译 kernel: ${NPU_COMPILER}"
    "${NPU_COMPILER}" -c "${KERNEL_SRC}" -o "${KERNEL_OUT}" \
        -I "${KERNEL_INC}" \
        -I "${ASCEND_TOOLKIT_HOME}/include"
else
    echo "[WARN] 未找到 npu-compiler: ${NPU_COMPILER}" >&2
    echo "       请通过 CANN 的算子构建工具（op_build / op-build）编译并打包 kernel。" >&2
fi

echo "[INFO] 构建完成。产物位于: ${BUILD_DIR}/"
echo "       - Host:  ${BUILD_DIR}/op_host/"
echo "       - Graph: ${BUILD_DIR}/op_host/src/op_graph/"
echo "       - Kernel: ${KERNEL_OUT}"

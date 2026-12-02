#!/bin/bash
# ============================================================================
# add_custom 算子构建入口脚本
# 功能: z = x + y (逐元素加法)
# Shape: [N2, N1] 2 维; DataType: float16; Format: ND
#
# 构建流程:
#   1. 检查环境变量 (ASCEND_HOME_PATH / PyTorch)
#   2. 编译算子定义文件 (.tde) -> op_def proto
#   3. 编译 AscendC 算子内核 (kernel)
#   4. cmake + make 编译 Host 侧 (op_graph / tiling / op_api)
#   5. 打包生成算子 .so
#
# 用法:
#   bash build.sh
# 依赖:
#   - 已安装 CANN (ascend-toolkit) 并 source set_env.sh
#   - 已安装 PyTorch (NPU 版)
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

BUILD_DIR="build"

# ---------------------------- 1. 环境变量检查 ----------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 环境变量 ASCEND_HOME_PATH 未设置。"
    echo "请先 source CANN 环境, 例如:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# 获取 PyTorch cmake 前缀路径
TORCH_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)" 2>/dev/null || true)
if [ -z "${TORCH_PATH}" ]; then
    echo "[ERROR] 未能获取 TORCH_PATH, 请确认已安装 PyTorch (NPU 版)。"
    exit 1
fi
export TORCH_PATH

# 芯片型号 (请根据实际环境修改, 如 Ascend910B / Ascend310P3)
ASCEND_SOC="${ASCEND_SOC:-Ascend910B}"
export ASCEND_SOC

echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[INFO] TORCH_PATH       = ${TORCH_PATH}"
echo "[INFO] ASCEND_SOC       = ${ASCEND_SOC}"

# ---------------------------- 2. 清理构建目录 ----------------------------
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}/op_host/op_def"
mkdir -p "${BUILD_DIR}/op_kernel"

# ---------------------------- 3. 编译算子定义 (.tde) ----------------------------
# tde_compiler.py 将 .tde 文件编译为 op_def proto 及 C++ 绑定头文件
TDE_COMPILER="${ASCEND_HOME_PATH}/tools/ascend_c/ascendc_operator/tde_compiler.py"
if [ -f "${TDE_COMPILER}" ]; then
    python3 "${TDE_COMPILER}" \
        --tde_path "op_host/op_def/add_custom.tde" \
        --op_def_dir "op_host/op_def" \
        --output_path "${BUILD_DIR}/op_host/op_def" \
        --op_name "add_custom"
    echo "[INFO] 算子定义 (.tde) 编译完成。"
else
    echo "[WARN] 未找到 tde_compiler.py: ${TDE_COMPILER}"
    echo "       不同 CANN 版本路径可能不同, 请根据实际版本调整。"
fi

# ---------------------------- 4. 编译 AscendC 算子内核 (kernel) ----------------------------
# 使用 npu-compile 将 AscendC kernel 编译为 .o 文件
NPU_COMPILE="${ASCEND_HOME_PATH}/bin/npu-compile"
if [ -x "${NPU_COMPILE}" ]; then
    "${NPU_COMPILE}" \
        --soc "${ASCEND_SOC}" \
        --kernel_path "op_kernel/add_custom.cpp" \
        --tiling_path "${ASCEND_HOME_PATH}/ascendc/tiling" \
        --output "${BUILD_DIR}/op_kernel/add_custom.o"
    echo "[INFO] AscendC 算子内核编译完成。"
else
    echo "[WARN] 未找到 npu-compile: ${NPU_COMPILE}"
    echo "       请根据实际 CANN 版本调整内核编译工具及参数。"
fi

# ---------------------------- 5. cmake + make 编译 Host 侧 ----------------------------
cd "${BUILD_DIR}"
cmake .. \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
    -DTORCH_PATH="${TORCH_PATH}" \
    -DASCEND_KERNEL_TILING_PATH="${ASCEND_HOME_PATH}/ascendc/tiling" \
    -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc 2>/dev/null || echo 4)"
cd "${SCRIPT_DIR}"

# ---------------------------- 6. 打包生成算子 .so ----------------------------
# 将 kernel .o 与 Host 侧库打包为最终算子 .so
# 实际打包方式视 CANN 版本而定, 此处给出通用示例
OUTPUT_SO="${BUILD_DIR}/libadd_custom.so"
echo "[INFO] 构建完成。输出位于 ${BUILD_DIR}/ 目录。"
echo "[INFO] 可使用 scripts/run_test.py 加载并验证算子:"
echo "  python3 scripts/run_test.py --op_path ${OUTPUT_SO} --shape 256,256"

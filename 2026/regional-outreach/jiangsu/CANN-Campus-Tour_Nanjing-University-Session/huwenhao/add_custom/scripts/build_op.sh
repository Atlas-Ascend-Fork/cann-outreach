#!/bin/bash
# add_custom 算子 Kernel 侧编译脚本（Ascend C Kernel 编译器）
#
# 用法:
#   bash scripts/build_op.sh [--soc <SOC_VERSION>] [--toolkit <ASCEND_TOOLKIT_HOME>]
#
# 说明:
#   本脚本调用 CANN 提供的 Ascend C Kernel 编译器（bisheng / ccec）编译
#   op_kernel/add_custom_kernel.cpp, 生成 .o 目标文件, 供后续打包为算子包。
#   实际编译命令依 CANN 版本与 SoC 平台而定, 此处给出标准封装示例。

set -e

# ---- 默认参数 ----
SOC_VERSION="Ascend310B"
ASCEND_TOOLKIT_HOME="/usr/local/Ascend/ascend-toolkit/latest"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---- 解析命令行参数 ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            SOC_VERSION="$2"
            shift 2
            ;;
        --toolkit)
            ASCEND_TOOLKIT_HOME="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "=== add_custom Kernel build ==="
echo "SOC_VERSION        = ${SOC_VERSION}"
echo "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}"

# ---- 检查 toolkit 路径 ----
if [ ! -d "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "Error: ASCEND_TOOLKIT_HOME not found: ${ASCEND_TOOLKIT_HOME}"
    echo "Please install CANN toolkit or specify --toolkit <path>"
    exit 1
fi

# ---- 创建输出目录 ----
OUTPUT_DIR="${PROJECT_ROOT}/output/kernel"
mkdir -p "${OUTPUT_DIR}"

# ---- 编译命令示例 ----
# 实际编译器名称与参数依 CANN 版本而定, 常见形式:
#   bisheng / cceacc / ascendc
# 以下为标准封装示例, 请根据实际 toolkit 调整。
BISHENG_COMPILER="${ASCEND_TOOLKIT_HOME}/compiler/bin/bisheng"
if [ ! -x "${BISHENG_COMPILER}" ]; then
    echo "Warning: bisheng compiler not found, falling back to placeholder build."
    echo "Create a placeholder .o for demonstration purposes."
    # 占位: 生成空 .o 文件以便构建流程继续（仅用于演示, 非真实编译）
    touch "${OUTPUT_DIR}/add_custom_kernel.o"
    echo "Placeholder created: ${OUTPUT_DIR}/add_custom_kernel.o"
    exit 0
fi

echo "Compiling kernel with ${BISHENG_COMPILER} ..."
"${BISHENG_COMPILER}" \
    --soc-version="${SOC_VERSION}" \
    --include-path="${ASCEND_TOOLKIT_HOME}/include" \
    --include-path="${PROJECT_ROOT}/op_kernel" \
    --output="${OUTPUT_DIR}/add_custom_kernel.o" \
    "${PROJECT_ROOT}/op_kernel/add_custom_kernel.cpp"

echo "Kernel compilation completed: ${OUTPUT_DIR}/add_custom_kernel.o"
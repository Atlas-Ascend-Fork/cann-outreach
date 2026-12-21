#!/bin/bash
# add_custom 算子构建入口脚本
#
# 用法:
#   bash build.sh [--soc <SOC_VERSION>] [--toolkit <ASCEND_TOOLKIT_HOME>] [--clean]
#
# 说明:
#   本脚本为算子构建的统一入口, 依次执行:
#     1. Host 侧编译（CMake + make, 生成 libadd_custom_host.so）;
#     2. Kernel 侧编译（调用 scripts/build_op.sh, 生成 .o 目标文件）;
#     3. 可选的算子包打包（将 Host 库与 Kernel 目标文件打包为可部署的算子包）。
#   实际编译命令依 CANN 版本与 SoC 平台而定, 请根据环境调整。

set -e

# ---- 默认参数 ----
SOC_VERSION="Ascend310B"
ASCEND_TOOLKIT_HOME="/usr/local/Ascend/ascend-toolkit/latest"
BUILD_DIR="build"
CLEAN=false

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"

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
        --clean)
            CLEAN=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: bash build.sh [--soc <SOC_VERSION>] [--toolkit <ASCEND_TOOLKIT_HOME>] [--clean]"
            exit 1
            ;;
    esac
done

echo "=== add_custom operator build ==="
echo "Project root       = ${PROJECT_ROOT}"
echo "SOC_VERSION        = ${SOC_VERSION}"
echo "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}"

# ---- 清理构建目录（可选） ----
if [ "${CLEAN}" = true ]; then
    echo "Cleaning build directory ..."
    rm -rf "${PROJECT_ROOT}/${BUILD_DIR}"
    rm -rf "${PROJECT_ROOT}/output"
fi

# ---- 创建构建目录 ----
mkdir -p "${PROJECT_ROOT}/${BUILD_DIR}"
cd "${PROJECT_ROOT}/${BUILD_DIR}"

# ---- 步骤 1: Host 侧编译 ----
echo ""
echo "=== Step 1: Building Host side ==="
cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME}" \
    "${PROJECT_ROOT}"

make -j"$(nproc)"

echo "Host side build completed: ${PROJECT_ROOT}/${BUILD_DIR}/libadd_custom_host.so"

# ---- 步骤 2: Kernel 侧编译 ----
echo ""
echo "=== Step 2: Building Kernel side ==="
bash "${PROJECT_ROOT}/scripts/build_op.sh" \
    --soc "${SOC_VERSION}" \
    --toolkit "${ASCEND_TOOLKIT_HOME}"

echo "Kernel side build completed: ${PROJECT_ROOT}/output/kernel/add_custom_kernel.o"

# ---- 步骤 3: 算子包打包（可选） ----
echo ""
echo "=== Step 3: Packaging operator ==="
PACKAGE_DIR="${PROJECT_ROOT}/output/add_custom_package"
mkdir -p "${PACKAGE_DIR}/lib"
mkdir -p "${PACKAGE_DIR}/kernel"

# 复制 Host 库
cp "${PROJECT_ROOT}/${BUILD_DIR}/libadd_custom_host.so" "${PACKAGE_DIR}/lib/"

# 复制 Kernel 目标文件
cp "${PROJECT_ROOT}/output/kernel/add_custom_kernel.o" "${PACKAGE_DIR}/kernel/"

# 生成算子元信息文件（示例）
cat > "${PACKAGE_DIR}/op_info.json" <<EOF
{
    "op_name": "AddCustom",
    "version": "1.0.0",
    "soc_version": "${SOC_VERSION}",
    "inputs": ["x", "y"],
    "outputs": ["z"],
    "dtype": "float16",
    "format": "ND",
    "shape": "2D [N2, N1]"
}
EOF

echo "Operator package created: ${PACKAGE_DIR}"
echo ""
echo "=== Build completed successfully ==="
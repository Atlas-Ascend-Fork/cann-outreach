#!/bin/bash
# ============================================================================
# gcd123 算子构建入口
#
# 用法:
#   bash build.sh                  # 默认目标芯片架构 Ascend910B
#   bash build.sh Ascend310P3      # 指定目标芯片架构
#
# 前置条件:
#   - 已安装 CANN 工具包(默认路径 /usr/local/Ascend/ascend-toolkit,
#     可通过环境变量 ASCEND_HOME_PATH 指定);
#   - 已安装 CMake(>= 3.16)。
#
# 构建流程:
#   1. 加载 CANN 环境(set_env.sh);
#   2. CMake 配置 + 编译:
#        op_host  -> msopconvert 生成算子 Proto 与 Host 库
#        op_kernel-> AscendC 编译器生成算子 Kernel 二进制
#   3. 产物统一输出至 <工程根目录>/output/。
# ============================================================================
set -e

BUILD_ROOT="$(cd "$(dirname "$0")" && pwd)"
SOC_VERSION="${1:-Ascend910B}"

# ------------------------- 1. 加载 CANN 环境 -------------------------
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit}"
if [ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    echo "错误: 未找到 ${ASCEND_HOME_PATH}/set_env.sh" >&2
    echo "请先安装 CANN 工具包, 或通过环境变量 ASCEND_HOME_PATH 指定其路径。" >&2
    exit 1
fi
# shellcheck disable=SC1091
source "${ASCEND_HOME_PATH}/set_env.sh"

# ------------------------- 2. 清理旧构建 -------------------------
rm -rf "${BUILD_ROOT}/build"
mkdir -p "${BUILD_ROOT}/build"

# ------------------------- 3. CMake 配置 + 编译 -------------------------
cd "${BUILD_ROOT}/build"
cmake "${BUILD_ROOT}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
    -DSOC_VERSION="${SOC_VERSION}"
make -j"$(nproc)"

echo ""
echo "============================================================"
echo "gcd123 算子构建完成"
echo "  目标芯片架构 : ${SOC_VERSION}"
echo "  算子产物目录 : ${BUILD_ROOT}/output/"
echo ""
echo "运行测试:"
echo "  python3 ${BUILD_ROOT}/scripts/test_gcd123.py"
echo "============================================================"

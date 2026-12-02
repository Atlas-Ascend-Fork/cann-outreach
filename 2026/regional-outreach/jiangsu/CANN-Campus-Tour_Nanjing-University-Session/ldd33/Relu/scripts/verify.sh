#!/bin/bash
# =============================================================================
# Relu算子一键验证脚本
#
# 功能：构建算子 -> 安装算子包 -> 编译验证程序 -> 运行并与CPU参考结果比对
#
# 前置条件：
#   1. 已安装CANN，且当前终端已加载CANN环境变量：
#        source /usr/local/Ascend/cann/set_env.sh   # 按实际CANN安装路径调整
#   2. 本机配备昇腾NPU
#
# 使用方法（在工程根目录或任意目录执行均可）：
#   bash scripts/verify.sh
#
# 验证通过标志：终端最后输出 "test pass"
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJECT_DIR}/build"
VENDOR_NAME="customize"

# 若未加载CANN环境变量，尝试自动加载
if [ -z "${ASCEND_HOME}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    for env_script in /usr/local/Ascend/cann/set_env.sh \
                      /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [ -f "${env_script}" ]; then
            echo "加载CANN环境: ${env_script}"
            # shellcheck disable=SC1090
            source "${env_script}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "错误: 未检测到CANN环境变量，请先执行: source /path/to/cann/set_env.sh"
    exit 1
fi

# CANN安装根目录（用于编译验证程序时查找头文件与动态库）
CANN_HOME="${ASCEND_HOME:-/usr/local/Ascend/cann}"
OP_API_DIR="${ASCEND_OPP_PATH:-${CANN_HOME}/opp}/vendors/${VENDOR_NAME}/op_api"

echo "=========================================="
echo " [1/4] 构建Relu算子"
echo "=========================================="
cd "${PROJECT_DIR}"
bash build.sh

RUN_FILE="$(find "${BUILD_DIR}" -name 'custom_opp_*.run' | head -n 1)"
if [ -z "${RUN_FILE}" ]; then
    echo "错误: 未找到 .run 算子包（${BUILD_DIR} 下应有 custom_opp_*.run）"
    exit 1
fi

echo "=========================================="
echo " [2/4] 安装算子包: ${RUN_FILE}"
echo "=========================================="
# 安装后算子库与头文件部署到 \$ASCEND_OPP_PATH/vendors/customize/ 下
bash "${RUN_FILE}"
export LD_LIBRARY_PATH="${OP_API_DIR}/lib:${LD_LIBRARY_PATH}"

echo "=========================================="
echo " [3/4] 编译验证程序 scripts/test_relu.cpp"
echo "=========================================="
g++ -std=c++17 "${SCRIPT_DIR}/test_relu.cpp" -o "${BUILD_DIR}/test_relu" \
    -I"${CANN_HOME}/include" \
    -I"${OP_API_DIR}/include" \
    -L"${CANN_HOME}/lib64" \
    -L"${OP_API_DIR}/lib" \
    -lcust_opapi -lnnopbase -lacl_rt \
    -Wl,-rpath,"${CANN_HOME}/lib64" \
    -Wl,-rpath,"${OP_API_DIR}/lib"

echo "=========================================="
echo " [4/4] 运行验证程序"
echo "=========================================="
"${BUILD_DIR}/test_relu"

echo "=========================================="
echo " 验证结束：程序输出 'test pass' 表示Relu算子验证通过"
echo "=========================================="

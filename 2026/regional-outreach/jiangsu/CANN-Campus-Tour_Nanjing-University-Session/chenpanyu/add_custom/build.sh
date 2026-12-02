#!/bin/bash
# ============================================================================
# add_custom 算子构建入口脚本
#
# 用法：
#   ./build.sh          # 构建算子（Host 库 + Kernel 库）
#   ./build.sh clean    # 仅清理构建产物
#
# 前置条件：
#   已安装 CANN 并配置环境变量：
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
# ============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"

# ---------------------------------------------------------------------------
# 1. 加载 CANN 环境
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    else
        echo "[ERROR] 未检测到 CANN 环境变量 ASCEND_HOME_PATH，请先执行："
        echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
        exit 1
    fi
fi
echo "INFO: ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# 目标芯片（可通过环境变量覆盖，默认 Ascend910B）
ASCEND_CHIP="${ASCEND_CHIP:-Ascend910B}"
echo "INFO: 目标芯片 = ${ASCEND_CHIP}"

# ---------------------------------------------------------------------------
# 2. 处理 clean 参数
# ---------------------------------------------------------------------------
if [ "$1" == "clean" ]; then
    echo "INFO: 清理构建产物 ${BUILD_DIR} ..."
    rm -rf "${BUILD_DIR}"
    echo "INFO: 清理完成"
    exit 0
fi

# ---------------------------------------------------------------------------
# 3. CMake 配置 + 编译
# ---------------------------------------------------------------------------
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
    -DASCEND_CHIP="${ASCEND_CHIP}" \
    -DCMAKE_BUILD_TYPE=Release

make -j"$(nproc)"

# ---------------------------------------------------------------------------
# 4. 打印构建产物
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo " 构建成功！产物列表："
echo "   Host 库  : ${BUILD_DIR}/op_host/libadd_custom_ophost.so"
echo "   Kernel 库 : ${BUILD_DIR}/op_kernel/libadd_custom_kernel.so"
echo "   设备对象  : ${BUILD_DIR}/op_kernel/add_custom_kernel.o"
echo "============================================================"
echo ""
echo " 后续步骤（详见 README.md）："
echo "   1. 检查环境与产物 : bash ${SCRIPT_DIR}/scripts/verify.sh"
echo "   2. 安装算子到 CANN 算子库路径"
echo "   3. 验证算子       : python3 ${SCRIPT_DIR}/scripts/test_add_custom.py"

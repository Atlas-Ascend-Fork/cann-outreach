#!/usr/bin/env bash
#===============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   ./build.sh                       # 使用默认构建目标 ascend910b
#   SOC_SERIES=ascend310p1 ./build.sh  # 指定其他构建目标
#
# 前置条件:
#   已安装 CANN（默认安装路径 /usr/local/Ascend/cann，
#   可通过环境变量 CANN_HOME 覆盖）。
#
# 构建产物:
#   build/custom_opp_<os>_<arch>.run（算子安装包，见 README 第 3 节）
#===============================================================================
set -euo pipefail

# 切换到工程根目录（本脚本所在目录）
cd "$(dirname "${BASH_SOURCE[0]}")"

# ---------- 1. 加载 CANN 环境 ----------
CANN_HOME="${CANN_HOME:-/usr/local/Ascend/cann}"
if [ ! -f "${CANN_HOME}/set_env.sh" ]; then
    echo "[ERROR] 未找到 CANN 环境: ${CANN_HOME}/set_env.sh" >&2
    echo "        请先安装 CANN，或通过环境变量 CANN_HOME 指定安装路径后重试。" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${CANN_HOME}/set_env.sh"

# ---------- 2. 构建目标（需与 op_host/add_custom.cpp 中 AddConfig 的型号一致） ----------
SOC_SERIES="${SOC_SERIES:-ascend910b}"
BUILD_DIR="build"

# ---------- 3. 配置工程 ----------
echo "==> 配置构建目标: ${SOC_SERIES}"
cmake -S . -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"

# ---------- 4. 编译 + 打包 ----------
echo "==> 编译 add_custom 算子"
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

# ---------- 5. 展示构建产物 ----------
echo "==> 构建完成，产物:"
ls -lh "${BUILD_DIR}"/custom_opp_*.run 2>/dev/null || ls -lh "${BUILD_DIR}"
echo ""
echo "下一步:"
echo "  1. 安装算子包:   ./${BUILD_DIR}/custom_opp_*.run"
echo "  2. 运行验证脚本: bash scripts/test.sh"

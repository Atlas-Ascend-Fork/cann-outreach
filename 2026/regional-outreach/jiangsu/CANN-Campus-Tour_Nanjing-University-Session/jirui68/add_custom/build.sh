#!/usr/bin/env bash
# ============================================================================
# build.sh —— add_custom 算子构建入口
#
# 功能：配置 CANN 编译环境，调用 CMake 完成 add_custom 算子包的编译与打包。
# 产物：./build/ 目录下的 .run 算子安装包。
#
# 用法：
#   ./build.sh                 # 使用默认设备系列（见下方 SOC_SERIES）
#   ./build.sh -s ascend310p   # 指定目标设备系列
# ============================================================================
set -e

# --- 定位 CANN 软件包（ascend-toolkit） -------------------------------------
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[build.sh] 错误：未找到 ASCEND_HOME_PATH：${ASCEND_HOME_PATH}"
    echo "[build.sh] 请设置 ASCEND_HOME_PATH 为你的 CANN 软件包路径。"
    exit 1
fi
export ASCEND_HOME_PATH

# 加载 CANN 编译环境（编译器、库路径等）。
if [ -f "${ASCEND_HOME_PATH}/bin/set_env.bash" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/bin/set_env.bash"
fi

# 目标设备系列。TODO: 请改为你的昇腾设备系列，
# 且需与 op_host/add_custom.cpp 的 AddConfig()、CMake 的 ASCEND_SOC_SERIES 一致。
SOC_SERIES="ascend910b"
while getopts "s:" opt; do
    case "${opt}" in
        s) SOC_SERIES="${OPTARG}" ;;
        *) echo "用法: $0 [-s <soc_series>]"; exit 1 ;;
    esac
done

BUILD_DIR="build"

echo "[build.sh] 配置 (SOC=${SOC_SERIES}) ..."
cmake -S . -B "${BUILD_DIR}" -DASCEND_SOC_SERIES="${SOC_SERIES}"

echo "[build.sh] 编译 ..."
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "[build.sh] 构建完成，算子包位于 ${BUILD_DIR}/ 目录："
ls -l "${BUILD_DIR}"/*.run 2>/dev/null || true

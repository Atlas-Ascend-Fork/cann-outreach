#!/bin/bash
# add_custom 自定义算子工程构建入口
# 编译产物：build/ 目录下的自定义算子安装包 custom_opp_*.run
# 用法：bash build.sh（可选追加 cmake 参数，如 -DASCEND_SOC_SERIES=ascend910b）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"

# 1. 加载 CANN 环境变量
if [ -f "${CANN_HOME}/set_env.sh" ]; then
    source "${CANN_HOME}/set_env.sh"
else
    echo "[ERROR] 未找到 ${CANN_HOME}/set_env.sh，请确认 CANN 安装路径或设置 ASCEND_HOME_PATH"
    exit 1
fi

# 2. CMake 配置（额外参数透传，如目标芯片型号）
cmake -S "${SCRIPT_DIR}" -B "${SCRIPT_DIR}/build" "$@"

# 3. 编译并打包
THREAD_NUM=$(nproc)
echo "[INFO] Building with ${THREAD_NUM} threads..."
cmake --build "${SCRIPT_DIR}/build" --target binary package --parallel "${THREAD_NUM}"

# 4. 提示产物位置
PKG_PATH=$(ls "${SCRIPT_DIR}"/build/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -n "${PKG_PATH}" ]; then
    echo "[INFO] Build completed: ${PKG_PATH}"
    echo "[INFO] Deploy: ./${PKG_PATH##*/}"
else
    echo "[ERROR] 未找到算子安装包 custom_opp_*.run，请检查编译日志"
    exit 1
fi

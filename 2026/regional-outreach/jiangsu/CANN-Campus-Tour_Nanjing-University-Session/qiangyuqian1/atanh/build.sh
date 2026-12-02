#!/bin/bash
# ============================================================
# atanh 算子构建入口脚本
# 用法：bash build.sh
# 说明：在装有 CANN Toolkit 的 Atlas 环境下执行，
#       编译 Host 侧并归集 Kernel 侧文件到 build_out/
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

# 1. 加载 CANN 环境变量
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [ -n "${ASCEND_HOME_PATH}" ]; then
    echo "[atanh] 使用已配置的 ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
else
    echo "[atanh] 警告：未检测到 CANN 环境，请确认已安装 CANN Toolkit"
fi

# 2. CMake 配置 + 编译 Host 侧
echo "[atanh] 开始配置 CMake ..."
cmake -B "${BUILD_DIR}" -S "${SCRIPT_DIR}" \
      -DCMAKE_BUILD_TYPE=Release

echo "[atanh] 开始编译 ..."
cmake --build "${BUILD_DIR}" -j8

# 3. 归集产物
cmake --install "${BUILD_DIR}" || true

echo "[atanh] 构建完成，产物目录：${BUILD_DIR}"
exit 0

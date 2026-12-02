#!/usr/bin/env bash
# ============================================================================
# Gcd123 AscendC 自定义算子构建入口
#
# 用法：
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 先加载 CANN 环境
#   ./build.sh
#
# 产物输出到 ./output/：
#   lib/libcust_opapi.so / ops/gcd123.tilingdef / kernel/gcd123_kernel.o
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

BUILD_DIR="${SCRIPT_DIR}/build"
INSTALL_DIR="${SCRIPT_DIR}/output"

echo "==================== Gcd123 build ===================="

# 1. 检查 CANN 环境
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH，请先执行："
    echo "    source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# 2. 清理并创建构建目录
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# 3. CMake 配置
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" ..

# 4. 编译
make -j"$(nproc)"

# 5. 安装产物
make install

echo "==================== Build complete ===================="
echo "[INFO] 产物目录：${INSTALL_DIR}"

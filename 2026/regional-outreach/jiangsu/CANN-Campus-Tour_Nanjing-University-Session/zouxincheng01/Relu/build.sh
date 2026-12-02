#!/bin/bash
# ============================================================
# Relu 自定义算子编译入口脚本
#
# 用法：
#   ./build.sh              # 正常编译
#   ./build.sh clean        # 清理构建目录
#
# 可配置环境变量：
#   ASCEND_HOME_PATH        CANN 软件包安装路径（默认 /usr/local/Ascend/ascend-toolkit/latest）
#   BUILD_DIR               构建输出目录（默认 build_out）
#   JOBS                    并行编译任务数（默认 nproc）
#
# 编译成功后在 ${BUILD_DIR} 下生成 custom_opp_<os>_<arch>.run 安装包
# ============================================================
set -euo pipefail

CUR_DIR=$(cd "$(dirname "$0")" || exit; pwd)
BUILD_DIR="${BUILD_DIR:-${CUR_DIR}/build_out}"
CANN_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
JOBS="${JOBS:-$(nproc)}"

# 清理
if [[ "${1:-}" == "clean" ]]; then
    echo "[Relu] 清理构建目录: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
    exit 0
fi

# 环境检查
if [[ ! -d "${CANN_PATH}" ]]; then
    echo "[Relu] 错误: 未找到 CANN 软件包路径 ${CANN_PATH}"
    echo "[Relu] 请先 source CANN 环境脚本或设置 ASCEND_HOME_PATH，例如:"
    echo "        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

echo "=========================================="
echo "Relu 自定义算子编译"
echo "  CANN 路径 : ${CANN_PATH}"
echo "  构建目录  : ${BUILD_DIR}"
echo "  并行任务  : ${JOBS}"
echo "=========================================="

# 配置 + 编译 + 打包
cmake -S "${CUR_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}"
cmake --build "${BUILD_DIR}" --target binary package -j"${JOBS}"

echo "=========================================="
echo "编译完成！安装包位于："
ls -1 "${BUILD_DIR}"/*.run 2>/dev/null || echo "未找到 .run 安装包，请检查上方编译日志"
echo "=========================================="
echo "部署方法："
echo "  ${BUILD_DIR}/custom_opp_*.run --install-path=\${HOME}"
echo "  source \${HOME}/vendors/customize/bin/set_env.bash"

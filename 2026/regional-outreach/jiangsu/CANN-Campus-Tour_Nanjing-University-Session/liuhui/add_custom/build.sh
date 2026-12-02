#!/bin/bash
# ============================================================
# build.sh — add_custom 算子一键编译脚本
#
# 用法：
#   bash build.sh [SOC]
#   SOC: Ascend310 (默认) | Ascend910
#
# 环境变量（可选）：
#   CANN_PACKAGE_PATH  — CANN toolkit 安装路径
# ============================================================

set -e

SOC="${1:-Ascend310}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "=========================================="
echo "  add_custom 算子编译"
echo "  SOC  : ${SOC}"
echo "  路径 : ${SCRIPT_DIR}"
echo "=========================================="

# 创建 build 目录
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# CMake 配置 + 编译
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC}" \
    -DCANN_PACKAGE_PATH="${CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}" \
    -DCMAKE_INSTALL_PREFIX="${SCRIPT_DIR}/install"

make -j$(nproc)

echo ""
echo "✅ 编译完成！"
echo "   输出文件: ${BUILD_DIR}/output/add_custom_op.so"
echo ""
echo "📌 后续步骤："
echo "   1. 将 .so 拷贝到算子包路径（如 \$CANN_PACKAGE_PATH/opp/pkg）"
echo "   2. 使用 atc 工具编译在线图（可选）："
echo "      atc --model=model.om --soc_version=${SOC:6} --input_shape=x:1,N2,N1,y:1,N2,N1 --output=./model_out"
echo "   3. 使用 acl 运行时加载执行"

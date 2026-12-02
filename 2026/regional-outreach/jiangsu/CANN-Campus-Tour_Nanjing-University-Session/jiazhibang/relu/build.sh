#!/bin/bash

# ============================================================================
# Relu 算子工程编译入口脚本（CANN 9.0 npu_op_* 构建体系）
#
# 用法：
#   bash build.sh            # 配置 + 编译 + 打包
#   bash build.sh -c         # 清理编译产物
#   bash build.sh -h         # 显示帮助
#
# 前提：Linux 环境，CANN 已安装且已执行 source set_env.sh，CMake >= 3.19
# 注意：编译前请将 ascendxxx 占位符替换为实际 AI 处理器型号（见 README.md）
# ============================================================================

set -e

cd "$(dirname "$0")"

BUILD_DIR="build_out"
JOBS=8

usage() {
    echo "用法: bash build.sh [选项]"
    echo "  (无参数)   配置 + 编译 + 打包"
    echo "  -c         清理编译产物 (${BUILD_DIR})"
    echo "  -h         显示本帮助"
}

case "${1:-}" in
    -c|--clean)
        rm -rf "${BUILD_DIR}"
        echo "已清理编译产物: ${BUILD_DIR}"
        exit 0
        ;;
    -h|--help)
        usage
        exit 0
        ;;
esac

# 1. CANN 环境检查
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "错误: 未设置 ASCEND_HOME_PATH，请先执行: source <CANN安装目录>/set_env.sh"
    exit 1
fi

echo "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# 2. 配置
cmake -S . -B "${BUILD_DIR}"

# 3. 编译并打包算子
cmake --build "${BUILD_DIR}" --target binary package --parallel ${JOBS}

echo ""
echo "编译完成，产物目录: ${PWD}/${BUILD_DIR}"
echo "部署算子包到 CANN: bash scripts/deploy.sh [vendor_name]"

#!/bin/bash
# ============================================================
# add_custom 算子一键构建脚本
#
# 用法：
#   bash build.sh          # 等价于 bash build.sh cpu
#   bash build.sh cpu      # CPU 域调试（ASCENDC_CPU_DEBUG，无需 NPU）
#   bash build.sh npu      # NPU 实机：调用 CANN 工具链编译算子包
#   bash build.sh clean    # 清理构建产物
#
# 可用环境变量覆盖默认 CANN 路径：
#   export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
# ============================================================
set -e

MODE=${1:-cpu}
PROJECT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${PROJECT_DIR}/build"

# CANN 路径：环境变量 > 默认值
if [ -z "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

clean() {
    rm -rf "${BUILD_DIR}"
    echo "INFO: cleaned ${BUILD_DIR}"
}

build_cpu() {
    echo "INFO: CANN path = ${ASCEND_CANN_PACKAGE_PATH}"
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" ..
    make -j"$(nproc)"
    echo "INFO: build done. Run test: ./test/add_custom_test"
}

build_npu() {
    echo "INFO: NPU build via CANN custom-op framework..."
    # 按 CANN 算子包框架编译（msopgen 生成的工程结构含 makefile，
    # 生成方式见 README.md「NPU 实机部署」）
    cd "${PROJECT_DIR}"
    if [ -f makefile ]; then
        make -j"$(nproc)"
    else
        echo "WARN: 未找到算子包 makefile。"
        echo "      请先用 msopgen 生成部署工程："
        echo "        msopgen gen -i op_def.json -f ascend910b -c custom_op add_custom"
        echo "      或参考 README.md 完成 NPU 部署配置。"
        exit 1
    fi
    echo "INFO: NPU build done."
}

case "${MODE}" in
    cpu)   build_cpu ;;
    npu)   build_npu ;;
    clean) clean ;;
    *)
        echo "用法: bash build.sh [cpu|npu|clean]"
        exit 1
        ;;
esac

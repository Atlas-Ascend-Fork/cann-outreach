#!/bin/bash
# ============================================================================
# build.sh - add_custom 算子工程编译脚本
#
# 用法:
#   ./build.sh [选项]
#
# 选项:
#   -c <path>   CANN 软件包路径（默认: $ASCEND_HOME_DIR，其次 /usr/local/Ascend/cann）
#   -v <soc>    AI 处理器型号标识（默认: ascend310b1），
#               必须与 op_host/add_custom.cpp 中 AddConfig 的型号一致
#   -j <num>    并行编译线程数（默认: 8）
#   -p <path>   编译完成后将生成的 .run 算子包安装到指定路径（可选）
#   -h          显示本帮助信息
#
# 编译流程:
#   1. cmake 配置，构建目录为 ./build
#   2. 编译算子二进制产物并打包，生成 custom_opp_<os>_<arch>.run
#   3. 将 .run 算子包收集到 ./build_out 目录
# ============================================================================

set -e

CURRENT_DIR=$(cd "$(dirname "$0")"; pwd)
BUILD_DIR="${CURRENT_DIR}/build"
OUTPUT_DIR="${CURRENT_DIR}/build_out"

# ---- 默认参数 ----
CANN_PKG_PATH="${ASCEND_HOME_DIR:-/usr/local/Ascend/cann}"
SOC_VERSION="ascend310b1"
JOB_NUM=8
INSTALL_PATH=""

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -c <path>   CANN 软件包路径（默认: \$ASCEND_HOME_DIR 或 /usr/local/Ascend/cann）"
    echo "  -v <soc>    AI 处理器型号标识（默认: ${SOC_VERSION}），需与 AddConfig 配置一致"
    echo "  -j <num>    并行编译线程数（默认: 8）"
    echo "  -p <path>   将生成的 .run 算子包安装到指定路径（可选）"
    echo "  -h          显示本帮助信息"
    echo ""
    echo "Examples:"
    echo "  ./build.sh"
    echo "  ./build.sh -c /usr/local/Ascend/cann -v ascend310b1 -j 16"
    echo "  ./build.sh -p /usr/local/Ascend/cann/opp/vendors/customize"
}

# ---- 解析参数 ----
while getopts "c:v:j:p:h" opt; do
    case $opt in
        c) CANN_PKG_PATH="$OPTARG" ;;
        v) SOC_VERSION="$OPTARG" ;;
        j) JOB_NUM="$OPTARG" ;;
        p) INSTALL_PATH="$OPTARG" ;;
        h) usage; exit 0 ;;
        *) usage; exit 1 ;;
    esac
done

# ---- 检查 CANN 软件包路径 ----
if [ ! -d "${CANN_PKG_PATH}" ]; then
    echo "[ERROR] CANN 软件包路径不存在: ${CANN_PKG_PATH}"
    echo "        请先配置环境变量（source <install_path>/set_env.sh），"
    echo "        或通过 -c 参数指定 CANN 软件包安装路径。"
    exit 1
fi

echo "=============================================="
echo " CANN 路径   : ${CANN_PKG_PATH}"
echo " 处理器型号  : ${SOC_VERSION}"
echo " 并行线程数  : ${JOB_NUM}"
echo "=============================================="

# ---- 清理并创建构建目录 ----
rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# ---- cmake 配置 ----
cmake "${CURRENT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_PKG_PATH}" \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}" \
    -Dvendor_name=customize \
    -DENABLE_SOURCE_PACKAGE=ON \
    -DENABLE_BINARY_PACKAGE=ON \
    -DASCEND_PYTHON_EXECUTABLE=python3 \
    -DCMAKE_INSTALL_PREFIX="${OUTPUT_DIR}"

# ---- 编译 ----
# 新版工程（npu_op_* 接口）提供 binary/package 目标；
# 旧版模板若不存在这两个目标，则回退为普通全量构建。
if cmake --build . --target binary package --parallel "${JOB_NUM}"; then
    echo "[INFO] 编译完成（binary + package 目标）"
else
    echo "[WARN] binary/package 目标不存在，回退为普通全量构建"
    cmake --build . --parallel "${JOB_NUM}"
fi

# ---- 收集 .run 算子包 ----
RUN_PKG=$(find "${OUTPUT_DIR}" "${BUILD_DIR}" -name "custom_opp_*.run" -type f 2>/dev/null | head -n 1 || true)
if [ -n "${RUN_PKG}" ]; then
    cp -f "${RUN_PKG}" "${OUTPUT_DIR}/"
    echo "[INFO] 算子包已生成: ${OUTPUT_DIR}/$(basename "${RUN_PKG}")"
else
    echo "[WARN] 未找到 custom_opp_*.run 算子包，请检查 ${OUTPUT_DIR} 目录下的编译产物"
    exit 1
fi

# ---- 安装算子包（可选）----
if [ -n "${INSTALL_PATH}" ]; then
    echo "[INFO] 安装算子包到: ${INSTALL_PATH}"
    "${OUTPUT_DIR}/$(basename "${RUN_PKG}")" --install-path="${INSTALL_PATH}"
    echo "[INFO] 安装完成。使用前请执行: source ${INSTALL_PATH}/bin/set_env.bash"
fi

echo "[INFO] add_custom 算子工程编译完成"

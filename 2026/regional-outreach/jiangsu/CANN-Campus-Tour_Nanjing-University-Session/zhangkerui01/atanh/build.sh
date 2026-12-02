#!/bin/bash
# ==========================================================
# atanh 自定义算子构建入口脚本
#
# 用法：
#   bash build.sh                          # 使用默认 SOC_VERSION (Ascend910B4)
#   bash build.sh -v Ascend310P3           # 指定芯片型号
#
# 依赖：
#   - 已安装 CANN 开发套件（含编译器与 AscendC Kernel 构建模块）
#   - 环境变量 ASCEND_HOME_PATH 指向 CANN 安装路径（或使用默认路径）
# ==========================================================
set -e

# ---------- 解析参数 ----------
SOC_VERSION="Ascend910B4"
while getopts "v:" opt; do
    case $opt in
        v) SOC_VERSION="$OPTARG" ;;
        *) echo "Usage: bash build.sh [-v soc_version]"; exit 1 ;;
    esac
done

# ---------- 定位 CANN 软件包 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "ERROR: CANN package not found at ${ASCEND_HOME_PATH}"
    echo "Please set ASCEND_HOME_PATH to your CANN installation path."
    exit 1
fi
export ASCEND_HOME_PATH
export ASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"

echo "INFO : CANN package path : ${ASCEND_HOME_PATH}"
echo "INFO : SOC version       : ${SOC_VERSION}"

cd "$(dirname "$0")"

# ---------- CMake 配置与构建 ----------
BUILD_DIR=build_out
cmake -B ${BUILD_DIR} \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
      -DSOC_VERSION="${SOC_VERSION}"

cmake --build ${BUILD_DIR} -j8

# ---------- 构建产物提示 ----------
echo "INFO : Build finished successfully."
echo "INFO : Operator package is under ${BUILD_DIR}/ (custom_opp_*.run if packaged as RUN)."
echo "INFO : Deploy it with: bash ${BUILD_DIR}/custom_opp_*.run"

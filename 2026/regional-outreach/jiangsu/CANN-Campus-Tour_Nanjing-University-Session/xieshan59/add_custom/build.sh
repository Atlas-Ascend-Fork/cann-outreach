#!/bin/bash
# build.sh — 编译自定义算子包（标准 msop 模板）
# 用法: bash build.sh [-v Ascend910B4] [-i /usr/local/Ascend/ascend-toolkit/latest]

# ================= 默认参数 =================
SOC_VERSION="Ascend910B4"
ASCEND_PATH=$(dirname $(command -v compiler 2>/dev/null) 2>/dev/null)
ASCEND_PATH=$(realpath ${ASCEND_PATH}/.. 2>/dev/null)
BUILD_DIR="build_out"
VERBOSE=""

# ================= 解析参数 =================
while true; do
    case "$1" in
    -h | --help) echo "用法: bash build.sh [-v 芯片型号] [-i CANN安装目录]"; exit 0 ;;
    -v) SOC_VERSION=$2; shift 2 ;;
    -i) ASCEND_PATH=$2; shift 2 ;;
    --verbose) VERBOSE="-v"; shift ;;
    --) shift; break ;;
    *) break ;;
    esac
done

if [ -z "$ASCEND_PATH" ]; then
    ASCEND_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi
export ASCEND_HOME_PATH=${ASCEND_PATH}
export SOC_VERSION

echo "[INFO] SOC_VERSION     = ${SOC_VERSION}"
echo "[INFO] ASCEND_HOME_PATH= ${ASCEND_HOME_PATH}"

# ================= 清理旧构建 =================
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# ================= CMake 配置 + 编译 + 安装 =================
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DSOC_VERSION=${SOC_VERSION} \
         -DCANN_VERSION=${CANN_VERSION} \
         -DCMAKE_INSTALL_PREFIX=$(pwd) \
    || exit 1

if [ "${VERBOSE}" == "-v" ]; then
    make -j8 VERBOSE=1 || exit 1
else
    make -j8 || exit 1
fi
make install || exit 1

echo "[INFO] 编译完成，算子包目录: $(pwd)"

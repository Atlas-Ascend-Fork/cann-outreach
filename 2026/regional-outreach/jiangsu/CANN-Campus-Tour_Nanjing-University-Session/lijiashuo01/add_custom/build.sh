#!/bin/bash
# build.sh —— add_custom 算子自定义算子包编译入口
# 用法: bash build.sh [-v] [-j N]
# 依赖: 已安装 CANN Toolkit 并执行 source set_env.sh
set -e

# 根据实际 CANN 安装路径修改, 默认使用环境变量 ASCEND_HOME_PATH
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d ${HOME}/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=${HOME}/Ascend/ascend-toolkit/latest
    else
        echo "[ERROR] 未找到 CANN Toolkit, 请先 source CANN 环境或设置 ASCEND_HOME_PATH"
        exit 1
    fi
fi

# 加载 CANN 环境变量
if [ -f ${ASCEND_HOME_PATH}/set_env.sh ]; then
    source ${ASCEND_HOME_PATH}/set_env.sh
fi

# 可选参数
VERBOSE=""
while getopts "vj:" opt; do
    case ${opt} in
        v) VERBOSE="-DCMAKE_VERBOSE_MAKEFILE=ON" ;;
        j) PARALLEL="-j${OPTARG}" ;;
        *) ;;
    esac
done
if [ -z "${PARALLEL}" ]; then
    NPROC=$(nproc 2>/dev/null || echo 8)
    PARALLEL="-j${NPROC}"
fi

BUILD_DIR=build_out
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

echo "[INFO] 使用 CANN 路径: ${ASCEND_HOME_PATH}"
cmake .. ${VERBOSE} \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
cmake --build . ${PARALLEL}

echo "[INFO] 编译完成, 算子包位于: $(pwd)/build_out/custom_opp_*.run (如生成)"

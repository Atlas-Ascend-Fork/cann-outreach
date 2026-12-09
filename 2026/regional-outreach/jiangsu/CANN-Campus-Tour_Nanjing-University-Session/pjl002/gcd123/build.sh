#!/bin/bash
# gcd123 算子工程编译入口脚本（在安装了 CANN 的 Linux 机器上执行）
set -e

script_path=$(cd "$(dirname "$0")"; pwd)
BUILD_DIR=${script_path}/build_out

# 定位 CANN 安装目录（优先级：BASE_LIBS_PATH > ASCEND_HOME_PATH > ASCEND_AICPU_PATH）
if [ -n "${BASE_LIBS_PATH}" ]; then
    export ASCEND_HOME_PATH=${BASE_LIBS_PATH}
elif [ -z "${ASCEND_HOME_PATH}" ] && [ -n "${ASCEND_AICPU_PATH}" ]; then
    export ASCEND_HOME_PATH=${ASCEND_AICPU_PATH}
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 安装目录，请先 export ASCEND_HOME_PATH=<ascend-toolkit 路径>"
    exit 1
fi

cmake_version=$(cmake --version | grep "cmake version" | awk '{print $3}')
if [ "$cmake_version" \< "3.19.0" ]; then
    # 旧版本 CMake：用 CANN 自带脚本将 CMakePresets.json 展开为命令行参数
    opts=$(python3 ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/preset_parse.py ${script_path}/CMakePresets.json)
    cmake -S ${script_path} -B ${BUILD_DIR} ${opts}
else
    # 新版本 CMake：直接使用预设
    cmake -S ${script_path} -B ${BUILD_DIR} --preset=default
fi

cmake --build ${BUILD_DIR} --target binary package -j$(nproc)

echo "=============================================="
echo " 编译完成。算子安装包位于: ${BUILD_DIR}/custom_opp_*.run"
echo " 安装: ./custom_opp_*.run"
echo " 部署后执行: source <安装路径>/vendors/customize/bin/set_env.bash"
echo "=============================================="

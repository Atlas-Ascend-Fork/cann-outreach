#!/bin/bash
# =============================================================================
# Relu算子构建入口脚本（AscendC / CANN npu_op_* 构建体系）
#
# 使用方法（在工程根目录执行）：
#   bash build.sh
#
# 前置条件：已加载CANN环境变量（脚本会尝试自动加载）：
#   source /usr/local/Ascend/cann/set_env.sh   # 按实际CANN安装路径调整
#
# 构建产物：build 目录下的 custom_opp_*.run 算子安装包
# 安装部署与验证方法见 README.md
# =============================================================================
set -e

# 若未加载CANN环境变量，尝试自动加载
if [ -z "${ASCEND_HOME}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    for env_script in /usr/local/Ascend/cann/set_env.sh \
                      /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [ -f "${env_script}" ]; then
            echo "加载CANN环境: ${env_script}"
            # shellcheck disable=SC1090
            source "${env_script}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "错误: 未检测到CANN环境变量。"
    echo "请先安装CANN，并在当前终端执行: source /path/to/cann/set_env.sh"
    exit 1
fi

# 清理旧构建目录
rm -rf build

echo "=========================================="
echo " 配置CMake"
echo "=========================================="
cmake -S . -B build

echo "=========================================="
echo " 编译Relu算子"
echo "=========================================="
cmake --build build --target binary package --parallel 8

echo "=========================================="
echo " 构建成功！"
echo " 算子包（.run）:"
find build -name 'custom_opp_*.run'
RUN_FILE="$(find build -name 'custom_opp_*.run' | head -n 1)"
echo " 安装: bash ${RUN_FILE}"
echo " 验证: bash scripts/verify.sh"
echo "=========================================="

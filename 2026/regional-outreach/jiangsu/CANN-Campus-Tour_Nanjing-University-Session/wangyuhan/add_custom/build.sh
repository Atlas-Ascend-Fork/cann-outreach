#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# add_custom 算子 一键构建脚本
#
# 用法：
#   ./build.sh                    # 默认 SOC_VERSION=ascend910b1
#   ./build.sh ascend310p3        # 指定其他芯片型号
#
# 前置条件：
#   - 已安装 CANN Toolkit，且已 source 环境变量（或已设置 ASCEND_HOME_PATH）
#   - 已安装 cmake >= 3.16、gcc/g++（Ascend 环境自带）
#
# 产物：build/ 下为中间产物，build_out/ 下为算子库文件
# ---------------------------------------------------------------------------
set -e

SOC_VERSION=${1:-ascend910b1}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

echo "==============================================="
echo " add_custom 算子构建"
echo " 工程目录  : ${SCRIPT_DIR}"
echo " SOC_VERSION: ${SOC_VERSION}"
echo "==============================================="

# 1. 检查 CANN 环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    else
        echo "[ERROR] 未找到 CANN Toolkit，请先执行：source /usr/local/Ascend/ascend-toolkit/set_env.sh"
        exit 1
    fi
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# 2. 清理旧产物（只清构建目录，不动源码）
rm -rf "${SCRIPT_DIR}/build" "${SCRIPT_DIR}/build_out"

# 3. 配置
cmake -S "${SCRIPT_DIR}" -B "${SCRIPT_DIR}/build" \
      -DSOC_VERSION="${SOC_VERSION}" \
      -DCMAKE_BUILD_TYPE=Release

# 4. 编译，按 CPU 核数并行
JOBS=$(nproc 2>/dev/null || echo 8)
cmake --build "${SCRIPT_DIR}/build" -j "${JOBS}"

echo "==============================================="
echo "[SUCCESS] 构建完成"
echo "算子库  : ${SCRIPT_DIR}/build_out"
echo "==============================================="

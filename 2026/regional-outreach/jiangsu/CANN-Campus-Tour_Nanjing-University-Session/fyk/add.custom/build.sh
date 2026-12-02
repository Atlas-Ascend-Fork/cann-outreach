#!/usr/bin/env bash
# ==============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   bash build.sh
#
# 流程:
#   1. 加载 CANN 环境 (source set_env.sh，注入 ASCEND_HOME_PATH 等)
#   2. 清理并创建 build/ 目录
#   3. cmake 配置
#   4. make 编译（Kernel 目标文件 + tiling 动态库 + 算子定义解析）
#   5. 提示产物位置
#
# 说明:
#   - 交付目录本身不包含 build/，build/ 由本脚本运行时生成。
#   - 最终算子包可安装到 $ASCEND_HOME_PATH/opp 目录后即可被图引擎/推理引擎调用。
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "============================================================"
echo "  add_custom operator build"
echo "============================================================"

# ------------------------------------------------------------------
# 1. 加载 CANN 环境
# ------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[build.sh] 未检测到 ASCEND_HOME_PATH，尝试自动加载 CANN 环境 ..."
    if [ -f "${HOME}/Ascend/ascend-toolkit/set_env.sh" ]; then
        source "${HOME}/Ascend/ascend-toolkit/set_env.sh"
    elif [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        source "/usr/local/Ascend/ascend-toolkit/set_env.sh"
    elif [ -f "/usr/local/Ascend/cann/set_env.sh" ]; then
        source "/usr/local/Ascend/cann/set_env.sh"
    else
        echo "[build.sh] [ERROR] 未找到 CANN 环境。请手动 source set_env.sh 后重试。"
        exit 1
    fi
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[build.sh] [ERROR] 加载环境后仍无 ASCEND_HOME_PATH。"
    exit 1
fi
echo "[build.sh] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# ------------------------------------------------------------------
# 2. 清理并创建 build 目录
# ------------------------------------------------------------------
BUILD_DIR="build"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# ------------------------------------------------------------------
# 3. cmake 配置
# ------------------------------------------------------------------
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}"

# ------------------------------------------------------------------
# 4. 编译
# ------------------------------------------------------------------
make -j"$(nproc)"

# ------------------------------------------------------------------
# 5. 完成
# ------------------------------------------------------------------
cd "${SCRIPT_DIR}"
echo "============================================================"
echo "  构建完成。产物位于: ${SCRIPT_DIR}/${BUILD_DIR}/"
echo "  可执行以下命令将算子安装到 CANN (按需调整路径):"
echo "    cp -r ${BUILD_DIR}/op_host ${ASCEND_HOME_PATH}/opp/"
echo "============================================================"

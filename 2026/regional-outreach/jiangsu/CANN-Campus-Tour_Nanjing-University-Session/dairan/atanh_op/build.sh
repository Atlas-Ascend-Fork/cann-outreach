#!/bin/bash
# =============================================================================
# atanh 算子构建入口脚本
#
# 用法：
#   source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
#   ./build.sh
# 也可显式指定 CANN 路径：
#   CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest ./build.sh
#
# 产物输出至 build/output/：
#   - MyAtanh_op_host.so  Host 侧算子库（注册、Tiling、InferShape）
#   - atanh_kernel.o      Kernel 侧编译产物
# =============================================================================
set -e

# ---------------------------------------------------------------------------
# 1. 确定 CANN 路径
# ---------------------------------------------------------------------------
if [ -z "${CANN_PATH}" ]; then
  if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
    CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest
  else
    echo "错误：未找到 CANN，请设置环境变量 CANN_PATH 指向 ascend-toolkit 目录"
    exit 1
  fi
fi

if [ ! -f "${CANN_PATH}/set_env.sh" ]; then
  echo "错误：${CANN_PATH}/set_env.sh 不存在，请检查 CANN_PATH"
  exit 1
fi

# ---------------------------------------------------------------------------
# 2. 加载 CANN 环境变量
# ---------------------------------------------------------------------------
source "${CANN_PATH}/set_env.sh"
echo "使用 CANN 路径: ${CANN_PATH}"

# ---------------------------------------------------------------------------
# 3. CMake 配置 + 编译
# ---------------------------------------------------------------------------
cd "$(dirname "$0")"
mkdir -p build
cd build
cmake .. -DCANN_PATH=${CANN_PATH}
make -j

echo ""
echo "构建完成，产物位于 $(cd "$(dirname "$0")" && pwd)/build/output/"

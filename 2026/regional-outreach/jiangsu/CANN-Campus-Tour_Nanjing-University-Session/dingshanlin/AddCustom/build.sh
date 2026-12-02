#!/bin/bash
# AddCustom 自定义算子编译入口脚本
# 用法：bash build.sh
# 产物：build/ 目录下的 .run 格式算子安装包

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}"

CANN_HOME="${CANN_HOME:-/usr/local/Ascend/cann}"

# 1. 加载 CANN 环境变量
if [ -f "${CANN_HOME}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${CANN_HOME}/set_env.sh"
else
    echo "[ERROR] 未找到 ${CANN_HOME}/set_env.sh，请确认 CANN 安装路径，"
    echo "        或通过 CANN_HOME=/path/to/cann bash build.sh 指定。"
    exit 1
fi

# 2. 检查 AI 处理器型号占位符是否已替换（需同时替换 CMakeLists 与 op_host 两处）
if grep -q "ascendxxx" CMakeLists.txt op_host/add_custom.cpp 2>/dev/null; then
    echo "[ERROR] 检测到型号占位符 ascendxxx 尚未替换，请先修改以下两处（保持一致）："
    echo "  1) CMakeLists.txt            -> set(ASCEND_SOC_SERIES \"ascendxxx\" ...)"
    echo "  2) op_host/add_custom.cpp    -> .AddConfig(\"ascendxxx\")"
    echo "例如 Atlas A2 系列可替换为 Ascend910B。"
    exit 1
fi

# 3. 配置并编译（产物：binary + package）
cmake -S . -B build
cmake --build build --target binary package --parallel "$(nproc)"

# 4. 提示产物位置
echo ""
echo "[OK] 编译完成。算子安装包位于："
ls -1 build/custom_opp_*.run 2>/dev/null || echo "[WARN] 未找到 custom_opp_*.run，请检查上方编译日志。"
echo "部署方式：./build/custom_opp_*.run"

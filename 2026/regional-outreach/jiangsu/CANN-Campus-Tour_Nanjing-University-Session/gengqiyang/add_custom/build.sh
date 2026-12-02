#!/bin/bash
# =============================================================================
# add_custom 算子工程 —— 编译入口脚本
#
# 功能：加载 CANN 环境变量 -> CMake 配置 -> 编译并打包算子（生成 .run 安装包）
#
# 用法：
#   ./build.sh               # 默认编译（构建目标见 CMakeLists.txt，默认 ascend910b）
#   ./build.sh clean         # 清理 build 目录后重新编译
#   ./build.sh -h | --help   # 查看帮助
#
# 编译成功后在 build/ 目录下生成 .run 格式的算子安装包，
# 部署与端到端验证见 README.md 第 4.3 / 4.4 节，或调用 scripts/install.sh。
# =============================================================================

set -e

# ---- 帮助信息 ----
usage() {
    grep -E '^#( |$)' "$0" | sed -e 's/^# //' -e '/^$/d'
    exit 0
}
if [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
    usage
fi

# ---- 加载 CANN 环境变量 ----
CANN_ENV_FILE="${ASCEND_CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
if [ -z "${ASCEND_HOME:-}" ] && [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    if [ -f "${CANN_ENV_FILE}" ]; then
        echo "[build.sh] 加载 CANN 环境变量: ${CANN_ENV_FILE}"
        # shellcheck disable=SC1090
        source "${CANN_ENV_FILE}"
    else
        echo "[build.sh] 警告: 未找到 CANN 环境脚本 ${CANN_ENV_FILE}"
        echo "[build.sh]        请手动执行 source <cann>/set_env.sh 后重试。"
    fi
fi

# ---- 检查 CMake ----
if ! command -v cmake >/dev/null 2>&1; then
    echo "[build.sh] 错误: 未找到 cmake，请先安装 CMake(>=3.19)。"
    exit 1
fi

# ---- 清理（可选）----
if [ "$1" == "clean" ]; then
    echo "[build.sh] 清理 build 目录 ..."
    rm -rf build
fi

# ---- CMake 配置 ----
echo "[build.sh] CMake 配置 ..."
cmake -S . -B build

# ---- 编译并打包 ----
echo "[build.sh] 开始编译（并行 8 线程）..."
cmake --build build --target binary package --parallel 8

# ---- 提示产物 ----
echo ""
echo "[build.sh] 编译完成！算子安装包位于 build/ 目录："
ls -1 build/*.run 2>/dev/null || echo "  (未找到 .run 文件，请检查上方编译日志)"
echo ""
echo "部署命令:  ./build/custom_opp_*.run   或   ./scripts/install.sh"
echo "详见 README.md 第 4.3 节（部署）与 4.4 节（端到端验证）。"

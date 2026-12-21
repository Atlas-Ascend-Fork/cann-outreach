#!/bin/bash
# build.sh —— atanh 算子构建入口
#
# 用法:
#   ./build.sh                          # 使用环境变量中的 CANN 路径
#   ASCEND_CANN_PACKAGE_PATH=/path ./build.sh
#
# 依赖:
#   - 已安装 CANN Toolkit（设置 ASCEND_TOOLKIT_HOME 或 ASCEND_HOME_PATH）
#   - cmake >= 3.16
#   - 处理器型号通过 CMakePresets 或 SoC 版本配置（默认 Ascend310B）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 解析 CANN 安装路径：优先 ASCEND_CANN_PACKAGE_PATH，其次 ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH
if [[ -z "${ASCEND_CANN_PACKAGE_PATH:-}" ]]; then
    if [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
        export ASCEND_CANN_PACKAGE_PATH="${ASCEND_TOOLKIT_HOME}"
    elif [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        export ASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
    else
        echo "错误: 未找到 CANN 安装路径。" >&2
        echo "请设置 ASCEND_TOOLKIT_HOME 或 ASCEND_HOME_PATH 环境变量，" >&2
        echo "或显式指定 ASCEND_CANN_PACKAGE_PATH=/path/to/cann ./build.sh" >&2
        exit 1
    fi
fi

if [[ ! -d "${ASCEND_CANN_PACKAGE_PATH}" ]]; then
    echo "错误: CANN 路径不存在: ${ASCEND_CANN_PACKAGE_PATH}" >&2
    exit 1
fi

echo "==> CANN 安装路径: ${ASCEND_CANN_PACKAGE_PATH}"
echo "==> 工程目录:     ${SCRIPT_DIR}"

# 清理旧构建产物
BUILD_DIR="${SCRIPT_DIR}/build_out"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# cmake 配置与编译
echo "==> cmake 配置..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}"

echo "==> 编译算子（binary）..."
cmake --build "${BUILD_DIR}" --target binary -j"$(nproc)"

echo "==> 打包算子（package）..."
cmake --build "${BUILD_DIR}" --target package -j"$(nproc)"

echo ""
echo "构建完成！产物目录: ${BUILD_DIR}"
ls -l "${BUILD_DIR}"/*.run 2>/dev/null || true
echo ""
echo "部署命令（如需安装到 CANN）:"
echo "  ./build_out/custom_opp_<target_os>_<target_architecture>.run"

#!/bin/bash
# ==============================================================================
# add_custom 算子工程构建入口
#
# 用法：
#   bash build.sh              # 编译 kernel 与 host，产物输出到 build/
#   bash build.sh --clean     # 清理 build/ 与 out/ 目录
#   bash build.sh --help     # 显示帮助
#
# 依赖环境：
#   - Ascend CANN toolkit（建议 >= 7.0），已执行：
#       source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   - bisheng 编译器（随 toolkit 提供）
#
# 产物：
#   build/add_custom_kernel.o   Ascend C 核函数目标文件
#   build/libadd_custom_host.so Host 侧共享库
#   out/                        （可选）算子安装包暂存目录
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUT_DIR="${SCRIPT_DIR}/out"

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

clean() {
    rm -rf "${BUILD_DIR}" "${OUT_DIR}"
    echo "[build.sh] 已清理 build/ 与 out/"
    exit 0
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --clean)  clean ;;
    "" )     ;;
    * )     echo "[build.sh] 未知参数: $1（--help 查看用法）"; exit 1 ;;
esac

# ------------------------------------------------------------------------------
# 1. 环境检查
# ------------------------------------------------------------------------------
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ] && [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "[build.sh] 警告: 未检测到 ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH。"
    echo "[build.sh] 请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

if ! command -v bisheng >/dev/null 2>&1; then
    echo "[build.sh] 错误: 未找到 bisheng 编译器，请确认 CANN toolkit 环境已加载。"
    exit 1
fi

SOC_VERSION="${SOC_VERSION:-910}"
NPU_ARCH="dav-v220"   # 910 系列；310P 等其它 SoC 请按需调整
echo "[build.sh] SoC 版本: ${SOC_VERSION} (NPU arch: ${NPU_ARCH})"

mkdir -p "${BUILD_DIR}"

# ------------------------------------------------------------------------------
# 2. 编译 Kernel 侧（Ascend C）
# ------------------------------------------------------------------------------
echo "[build.sh] 编译 op_kernel/add_custom_kernel.cpp ..."
bisheng --npu-arch="${NPU_ARCH}" -O2 -std=c++17 \
    -c "${SCRIPT_DIR}/op_kernel/add_custom_kernel.cpp" \
    -o "${BUILD_DIR}/add_custom_kernel.o" \
    -I "${SCRIPT_DIR}/op_host" \
    -I "${SCRIPT_DIR}/op_kernel" \
    -I "${ASCEND_TOOLKIT_HOME}/include" \
    -I "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
echo "[build.sh] Kernel 编译完成: ${BUILD_DIR}/add_custom_kernel.o"

# ------------------------------------------------------------------------------
# 3. 编译 Host 侧（系统编译器 + ACL 库）
# ------------------------------------------------------------------------------
echo "[build.sh] 编译 op_host/ ..."
TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH}}"
c++ -std=c++17 -O2 -fPIC -shared \
    "${SCRIPT_DIR}/op_host/add_custom_host.cpp" \
    "${SCRIPT_DIR}/op_host/add_custom_tiling.cpp" \
    -o "${BUILD_DIR}/libadd_custom_host.so" \
    -I "${SCRIPT_DIR}/op_host" \
    -I "${SCRIPT_DIR}/op_kernel" \
    -I "${TOOLKIT_HOME}/include" \
    -I "${TOOLKIT_HOME}/aarch64-linux/include" \
    -L "${TOOLKIT_HOME}/aarch64-linux/lib64" \
    -L "${TOOLKIT_HOME}/lib64" \
    -lascendcl -lacl_acl_single_op -lstdc++
echo "[build.sh] Host 编译完成: ${BUILD_DIR}/libadd_custom_host.so"

# ------------------------------------------------------------------------------
# 4. 生成算子元数据（供安装与调试使用）
# ------------------------------------------------------------------------------
cat > "${BUILD_DIR}/add_custom_op_meta.json" <<'EOF'
{
  "op_type": "AddCustom",
  "op_impl": "AddCustomKernel",
  "input_desc":  ["x", "y"],
  "output_desc": ["z"],
  "dtype": "float16",
  "format": "ND",
  "shape": "[N2, N1]",
  "formula": "z = x + y"
}
EOF

echo "[build.sh] 全部编译完成。产物目录: ${BUILD_DIR}/"
echo "[build.sh] 验证方法见 README.md（scripts/run_test.sh）。"

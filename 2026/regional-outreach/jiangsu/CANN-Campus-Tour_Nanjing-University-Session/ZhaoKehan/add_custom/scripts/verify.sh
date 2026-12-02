#!/usr/bin/env bash
# ============================================================================
# verify.sh — add_custom 算子验证脚本
#
# 包含三个层次的验证：
#   1. 工程文件完整性检查（目录与关键文件）
#   2. 构建验证（调用 build.sh，检查构建产物）
#   3. Tiling 逻辑验证（scripts/gen_tiling.py 模拟多核切分与对齐校验）
#
# 用法:
#   bash scripts/verify.sh            # 使用环境变量或默认 CANN 路径
#   bash scripts/verify.sh <cann路径> # 显式指定 CANN 安装路径
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CANN_PATH="${1:-}"

PASS=0
FAIL=0

check() {
    local name="$1"
    local result="$2"
    if [ "${result}" -eq 0 ]; then
        echo "[PASS] ${name}"
        PASS=$((PASS + 1))
    else
        echo "[FAIL] ${name}"
        FAIL=$((FAIL + 1))
    fi
}

echo "==================== 1. 工程文件完整性检查 ===================="
for item in \
    "op_host/src/add_custom.cpp" \
    "op_host/src/add_custom_tiling.cpp" \
    "op_host/inc/add_custom.h" \
    "op_host/inc/add_custom_tiling.h" \
    "op_kernel/add_custom.cpp" \
    "build.sh" \
    "CMakeLists.txt" \
    "README.md"
do
    [ -f "${PROJECT_DIR}/${item}" ]
    check "文件存在: ${item}" $?
done

echo ""
echo "==================== 2. 构建验证 ===================="
BUILD_ARGS=""
if [ -n "${CANN_PATH}" ]; then
    BUILD_ARGS="-p ${CANN_PATH}"
fi
bash "${PROJECT_DIR}/build.sh" ${BUILD_ARGS}
check "算子构建" $?

[ -f "${PROJECT_DIR}/build/output/libadd_custom_host.so" ]
check "Host 库产物存在: libadd_custom_host.so" $?

[ -f "${PROJECT_DIR}/build/output/libadd_custom_kernel.so" ]
check "Kernel 库产物存在: libadd_custom_kernel.so" $?

echo ""
echo "==================== 3. Tiling 逻辑验证 ===================="
# 覆盖：常规对齐 / 大张量多块 / 尾部非对齐 / 恰好 16 元素 / 小于 16 元素
for shape in "8,4096" "16,32768" "3,5000" "1,16" "5,15"; do
    python3 "${SCRIPT_DIR}/gen_tiling.py" --shape "${shape}" > /dev/null
    check "Tiling 切分校验: shape=[${shape}]" $?
done

echo ""
echo "==================== 验证结果 ===================="
echo "通过: ${PASS}, 失败: ${FAIL}"
if [ "${FAIL}" -gt 0 ]; then
    echo "[FAIL] 存在未通过的验证项"
    exit 1
fi
echo "[PASS] 全部验证通过"

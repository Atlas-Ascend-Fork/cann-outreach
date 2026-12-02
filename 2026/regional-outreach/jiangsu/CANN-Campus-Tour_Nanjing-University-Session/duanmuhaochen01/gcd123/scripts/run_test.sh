#!/bin/bash
# =============================================================================
# run_test.sh - 构建算子并执行验证流程
#
# 步骤：
#   1. 构建算子 (build.sh)
#   2. 生成测试数据 + 黄金输出 (gen_data.py)
#   3. 若存在算子输出 out.bin，则逐用例校验 (verify_result.py)
#
# 说明：真正产生 out.bin 需要在 NPU 上运行已部署的算子（通过 aclnn / ATC
# 调用样例），本脚本只负责构建、造数，并校验已存在的 out.bin；缺少 out.bin
# 的用例会被跳过并提示。
#
# 用法：
#   bash scripts/run_test.sh [soc_version]
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
SOC_VERSION="${1:-ascend910b1}"
TEST_DATA="${PROJECT_DIR}/test_data"

echo "=== Step 1: build operator ==="
bash "${PROJECT_DIR}/build.sh" "${SOC_VERSION}"

echo ""
echo "=== Step 2: generate test data + golden ==="
python3 "${SCRIPT_DIR}/gen_data.py" --outdir "${TEST_DATA}"

echo ""
echo "=== Step 3: verify results ==="
pass=0
fail=0
for case_dir in "${TEST_DATA}"/case*; do
    [ -d "${case_dir}" ] || continue
    out="${case_dir}/out.bin"
    if [ ! -f "${out}" ]; then
        echo "[verify] SKIP $(basename "${case_dir}"): out.bin not found (run the deployed operator first)"
        continue
    fi
    if python3 "${SCRIPT_DIR}/verify_result.py" --outdir "${case_dir}"; then
        pass=$((pass + 1))
    else
        fail=$((fail + 1))
    fi
done

echo ""
echo "=== done: ${pass} passed, ${fail} failed ==="
[ "${fail}" -eq 0 ]

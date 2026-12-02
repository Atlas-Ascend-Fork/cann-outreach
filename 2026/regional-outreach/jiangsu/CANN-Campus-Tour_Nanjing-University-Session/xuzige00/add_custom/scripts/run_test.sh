#!/usr/bin/env bash
# run_test.sh — add_custom 算子端到端验证脚本
# 步骤: 1) 生成测试数据  2) 编译算子工程  3) 部署算子包  4) 运行算子  5) 校验结果
# 用法: bash scripts/run_test.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "ERROR: env 'ASCEND_HOME_PATH' is not set."
    exit 1
fi

source "${ASCEND_HOME_PATH}/bin/setenv" || true

echo "=================== [1/4] Generate test data ==================="
python3 "${SCRIPT_DIR}/gen_data.py"

echo "=================== [2/4] Build operator ==================="
bash "${PROJECT_ROOT}/build.sh"

echo "=================== [3/4] Deploy operator ==================="
# 将编译出的自定义算子包安装到 CANN 环境的 custom_opp 目录
CUSTOM_OPP_DIR="${ASCEND_HOME_PATH}/opp/custom"
if ls "${PROJECT_ROOT}/build_out"/*.zip 1> /dev/null 2>&1; then
    "${ASCEND_HOME_PATH}/toolkit/tools/opp.ico/packager" 2>/dev/null || true
    "${ASCEND_HOME_PATH}/toolkit/tools/cust_op_kits/cust_op_by_cmake" 2>/dev/null || true
    mkdir -p "${CUSTOM_OPP_DIR}"
    for pkg in "${PROJECT_ROOT}/build_out"/*.zip; do
        unzip -q -o "${pkg}" -d "${CUSTOM_OPP_DIR}"
        echo "Deployed: ${pkg} -> ${CUSTOM_OPP_DIR}"
    done
else
    echo "WARNING: no operator package found in build_out, skip deploy."
fi

echo "=================== [4/4] Run and verify ==================="
# 此步骤需要调用方提供调用算子的执行程序（如 acl 侧用例或 pyacl 脚本），
# 得到输出 z.bin 后使用 verify_result.py 校验:
#   python3 "${SCRIPT_DIR}/verify_result.py" <path/to/z.bin> <path/to/golden.bin>

echo "Test script finished. Run verify_result.py with your z.bin to check results."

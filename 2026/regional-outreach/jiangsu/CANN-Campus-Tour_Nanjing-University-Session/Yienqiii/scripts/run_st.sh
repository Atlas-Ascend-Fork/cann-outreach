#!/bin/bash
# Gcd123 算子 ST（系统测试）脚本
# 功能: 使用 msopst 运行 example/gcd123_case.json 中的测试用例
# 用法: sh scripts/run_st.sh [soc_version]   例如: sh scripts/run_st.sh ascend910b
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT_DIR=$(dirname "$SCRIPT_DIR")
cd "$ROOT_DIR"

SOC_VERSION=${1:-ascend910b}

# 查找 msopst 工具
if command -v msopst >/dev/null 2>&1; then
    MSOPST="msopst"
elif [ -n "$ASCEND_HOME_PATH" ] && [ -x "$ASCEND_HOME_PATH/tools/ascend_system_test/ascend_system_test.py" ]; then
    MSOPST=""   # 旧版使用 ascend_system_test.py
else
    echo "ERROR: 未找到 msopst 工具，请先 source CANN 环境变量" >&2
    exit 1
fi

if [ -n "$MSOPST" ]; then
    msopst run -i example/gcd123_case.json -soc "${SOC_VERSION}" -out st_out
else
    python3 "${ASCEND_HOME_PATH}/tools/ascend_system_test/ascend_system_test.py" \
        -b example/gcd123_case.json \
        -n "Test_Gcd123" \
        -d "${SOC_VERSION}"
fi

echo "ST 完成，结果目录: st_out（若使用 msopst）"

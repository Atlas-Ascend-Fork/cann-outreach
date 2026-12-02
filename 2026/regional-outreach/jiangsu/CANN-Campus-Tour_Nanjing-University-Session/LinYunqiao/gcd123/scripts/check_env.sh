#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# gcd123 环境预检查脚本
# 用法: bash scripts/check_env.sh

PASS=0
FAIL=0

check() {
    local name=$1
    local result=$2
    if [ "$result" -eq 0 ]; then
        echo "[PASS] ${name}"
        PASS=$((PASS + 1))
    else
        echo "[FAIL] ${name}"
        FAIL=$((FAIL + 1))
    fi
}

echo "================ CANN 环境预检查 ================"

# 1. CANN 环境变量
if [ -n "${ASCEND_HOME_PATH}" ]; then
    check "ASCEND_HOME_PATH 环境变量" 0
    echo "       取值: ${ASCEND_HOME_PATH}"
else
    check "ASCEND_HOME_PATH 环境变量（请先 source set_env.sh）" 1
fi

# 2. ccec 编译器
if [ -n "${ASCEND_HOME_PATH}" ] && [ -x "${ASCEND_HOME_PATH}/tools/ccec_compiler/bin/ccec" ]; then
    check "ccec 编译器" 0
else
    check "ccec 编译器" 1
fi

# 3. cmake
command -v cmake >/dev/null 2>&1; check "cmake" $?

# 4. g++
command -v g++ >/dev/null 2>&1; check "g++" $?

# 5. python3
command -v python3 >/dev/null 2>&1; check "python3" $?

# 6. mindspore
python3 -c "import mindspore" >/dev/null 2>&1
check "mindspore（验证脚本依赖）" $?

# 7. numpy
python3 -c "import numpy" >/dev/null 2>&1
check "numpy（验证脚本依赖）" $?

echo "------------------------------------------------------------"
echo "合计: ${PASS} 项通过, ${FAIL} 项失败"
if [ "$FAIL" -gt 0 ]; then
    echo "存在失败项，请参照 README.md 中的环境要求进行修复"
    exit 1
fi
echo "全部检查通过"

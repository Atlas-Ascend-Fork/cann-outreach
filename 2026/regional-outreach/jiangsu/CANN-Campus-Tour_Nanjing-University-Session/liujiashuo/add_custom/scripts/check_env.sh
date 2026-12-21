#!/usr/bin/env bash
# add_custom 构建环境检查脚本
#
# 用法：
#   ./scripts/check_env.sh
#
# 检查项：
#   1. ASCEND_TOOLKIT_HOME / ASCEND_TOOLKIT_TOOLCHAIN 环境变量
#   2. CANN 头文件与核心库是否存在
#   3. CCE 编译器 ccec 是否可用
#   4. cmake / g++ / python3 / numpy 是否就绪

set -uo pipefail

FAILED=0

check() {
    local name="$1"
    local ok="$2"
    if [ "$ok" = "yes" ]; then
        echo "[OK]   $name"
    else
        echo "[FAIL] $name"
        FAILED=1
    fi
}

# 1. 环境变量
if [ -n "${ASCEND_TOOLKIT_HOME:-}" ] && [ -d "${ASCEND_TOOLKIT_HOME}" ]; then
    check "ASCEND_TOOLKIT_HOME (${ASCEND_TOOLKIT_HOME})" yes
else
    check "ASCEND_TOOLKIT_HOME is set and is a directory" no
fi

TOOLCHAIN="${ASCEND_TOOLKIT_TOOLCHAIN:-${ASCEND_TOOLKIT_HOME:-}/toolchain}"
if [ -d "${TOOLCHAIN}" ]; then
    check "toolchain directory (${TOOLCHAIN})" yes
else
    check "toolchain directory (${TOOLCHAIN})" no
fi

# 2. 头文件与库
if [ -f "${ASCEND_TOOLKIT_HOME:-/nonexist}/include/register/op_def_registry.h" ] ||
   [ -d "${ASCEND_TOOLKIT_HOME:-/nonexist}/include" ]; then
    check "CANN include directory" yes
else
    check "CANN include directory" no
fi

if [ -f "${ASCEND_TOOLKIT_HOME:-/nonexist}/lib64/libascendcl.so" ]; then
    check "libascendcl.so" yes
else
    check "libascendcl.so" no
fi

# 3. CCE 编译器
if command -v ccec >/dev/null 2>&1 ||
   [ -x "${ASCEND_TOOLKIT_HOME:-/nonexist}/aarch64-linux-gnu/bin/ccec" ]; then
    check "ccec compiler" yes
else
    check "ccec compiler" no
fi

# 4. 构建工具
for tool in cmake g++ python3; do
    if command -v "$tool" >/dev/null 2>&1; then
        check "$tool" yes
    else
        check "$tool" no
    fi
done

if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy" >/dev/null 2>&1; then
    check "python3 numpy" yes
else
    check "python3 numpy" no
fi

if [ "$FAILED" -eq 0 ]; then
    echo "environment check: PASS"
    exit 0
fi
echo "environment check: FAIL (see [FAIL] items above)"
exit 1
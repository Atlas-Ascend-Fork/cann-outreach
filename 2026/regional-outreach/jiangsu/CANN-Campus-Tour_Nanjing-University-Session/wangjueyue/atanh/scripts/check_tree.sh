#!/bin/bash
# 交付目录自检脚本：检查算子工程根目录规范与交付物纯净性
# 用法：bash check_tree.sh [工程根目录]，默认为脚本所在目录的上一级
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ $# -ge 1 ]; then
    ROOT="$1"
fi

fail=0

echo "[INFO] Checking delivery tree at: ${ROOT}"

# 1. 根目录只允许六项
expected="README.md CMakeLists.txt build.sh op_host op_kernel scripts"
actual="$(ls -A "${ROOT}" | sort | tr '\n' ' ' | sed 's/ $//')"
if [ "${actual}" = "README.md CMakeLists.txt build.sh op_host op_kernel scripts" ]; then
    echo "[OK]   Root directory contains exactly the 6 required items."
else
    echo "[FAIL] Root directory items: ${actual}"
    echo "       Expected: ${expected}"
    fail=1
fi

# 2. 不得包含 Git 元数据、缓存、编译产物、日志、压缩包
bad="$(find "${ROOT}" \( \
    -name .git -o -name .gitignore -o -name .gitattributes \
    -o -name .gitmodules -o -name .gitkeep \
    -o -name '__pycache__' -o -name '*.pyc' \
    -o -name build -o -name build_out -o -name '*.o' -o -name '*.so' \
    -o -name '*.log' -o -name '*.zip' -o -name '*.tar' -o -name '*.tar.gz' \
    -o -name '*.run' \) -print 2>/dev/null)"
if [ -z "${bad}" ]; then
    echo "[OK]   No Git metadata / cache / build artifacts / logs / archives found."
else
    echo "[FAIL] Forbidden files found:"
    echo "${bad}"
    fail=1
fi

if [ ${fail} -eq 0 ]; then
    echo "[INFO] All checks passed."
else
    echo "[INFO] Checks FAILED, see above."
    exit 1
fi

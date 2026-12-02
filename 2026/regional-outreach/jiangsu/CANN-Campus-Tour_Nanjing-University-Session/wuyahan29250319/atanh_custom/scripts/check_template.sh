#!/usr/bin/env bash
# =============================================================================
# 按六项模板自检 atanh 算子工程根目录
#
#   用法：bash scripts/check_template.sh [算子工程目录]
#   不传参数时检查本脚本所在工程的根目录
# =============================================================================
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=${1:-$(cd "${SCRIPT_DIR}/.." && pwd)}

EXPECT_ITEMS=(op_host op_kernel scripts build.sh CMakeLists.txt README.md)
FORBIDDEN=(test tests .git .gitignore build output .cache __pycache__)

fail=0

echo "检查目录：${ROOT_DIR}"
echo

if [[ ! -d "${ROOT_DIR}" ]]; then
    echo "FAIL: 目录不存在"
    exit 1
fi

# 1. 根目录必须正好是六项
actual_count=$(find "${ROOT_DIR}" -maxdepth 1 -mindepth 1 -not -name '.*' | wc -l | tr -d ' ')
echo "[1] 根目录条目数：${actual_count}（应为 6）"
if [[ "${actual_count}" != "6" ]]; then
    echo "    实际条目："
    find "${ROOT_DIR}" -maxdepth 1 -mindepth 1 -not -name '.*' -printf '      %f\n' 2>/dev/null ||
        ls -A "${ROOT_DIR}" | sed 's/^/      /'
    fail=1
fi

# 2. 六项是否齐全，类型是否正确
echo "[2] 六项模板："
for item in "${EXPECT_ITEMS[@]}"; do
    if [[ -e "${ROOT_DIR}/${item}" ]]; then
        echo "    OK   ${item}"
    else
        echo "    缺失 ${item}"
        fail=1
    fi
done

# 3. 三个目录不能为空
echo "[3] 目录内容："
for dir in op_host op_kernel scripts; do
    if [[ -d "${ROOT_DIR}/${dir}" ]]; then
        count=$(find "${ROOT_DIR}/${dir}" -maxdepth 1 -type f | wc -l | tr -d ' ')
        echo "    ${dir}: ${count} 个文件"
        [[ "${count}" -eq 0 ]] && fail=1
    fi
done

# 4. 禁止出现的多余内容
echo "[4] 禁止提交的内容："
for name in "${FORBIDDEN[@]}"; do
    if [[ -e "${ROOT_DIR}/${name}" ]]; then
        echo "    发现 ${name}，需要删除"
        fail=1
    fi
done
[[ ${fail} -eq 0 ]] && echo "    未发现"

echo
if [[ ${fail} -eq 0 ]]; then
    echo "PASS: 工程目录符合六项模板"
    exit 0
fi
echo "FAIL: 请按上面的提示修正后再提交"
exit 1

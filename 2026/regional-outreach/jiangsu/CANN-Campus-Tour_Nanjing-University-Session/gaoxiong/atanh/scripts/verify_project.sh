#!/bin/sh
# verify_project.sh - atanh 自定义算子工程静态结构自检
#
# 只做静态检查：不依赖 CANN、不依赖 python、不执行 git、不产生任何文件。
# 每条检查打印 [PASS]/[FAIL]，有任何失败则汇总并以非 0 退出。

set -u

case "$0" in
    */*)  SCRIPT_DIR=${0%/*} ;;
    *\\*) SCRIPT_DIR=${0%\\*} ;;
    *)    SCRIPT_DIR=. ;;
esac
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
if [ -z "$ROOT" ]; then
    printf '[FAIL] 无法解析工程根目录\n' >&2
    exit 1
fi

TOTAL=0
FAILED=0

pass() {
    TOTAL=$((TOTAL + 1))
    printf '[PASS] %s\n' "$1"
}

fail() {
    TOTAL=$((TOTAL + 1))
    FAILED=$((FAILED + 1))
    printf '[FAIL] %s\n' "$1"
}

section() {
    printf '\n---- %s ----\n' "$1"
}

# check_file <相对路径> <说明>
check_file() {
    if [ -f "$ROOT/$1" ] && [ -s "$ROOT/$1" ]; then
        pass "$2"
    elif [ -f "$ROOT/$1" ]; then
        fail "$2（文件存在但为空）"
    else
        fail "$2（文件缺失）"
    fi
}

# check_contains <相对路径> <固定字符串> <说明>
check_contains() {
    if [ ! -f "$ROOT/$1" ]; then
        fail "$3（文件缺失）"
    elif grep -q -F -- "$2" "$ROOT/$1" 2>/dev/null; then
        pass "$3"
    else
        fail "$3（未找到内容: $2）"
    fi
}

in_list() {
    case " $2 " in
        *" $1 "*) return 0 ;;
        *) return 1 ;;
    esac
}

EXPECTED_ROOT='CMakeLists.txt README.md build.sh op_host op_kernel scripts'

printf 'atanh 工程静态自检\n'
printf '工程根目录: %s\n' "$ROOT"

section '1. 根目录第一层结构'
ACTUAL_ROOT=$(ls -A "$ROOT" 2>/dev/null | LC_ALL=C sort | tr '\n' ' ' | sed 's/  */ /g; s/ $//')
if [ "$ACTUAL_ROOT" = "$EXPECTED_ROOT" ]; then
    pass "根目录第一层恰为 6 项: $EXPECTED_ROOT"
else
    fail "根目录第一层不符合要求"
    printf '        期望: %s\n' "$EXPECTED_ROOT"
    printf '        实际: %s\n' "$ACTUAL_ROOT"
    for item in $ACTUAL_ROOT; do
        in_list "$item" "$EXPECTED_ROOT" || printf '        多余: %s\n' "$item"
    done
    for item in $EXPECTED_ROOT; do
        in_list "$item" "$ACTUAL_ROOT" || printf '        缺失: %s\n' "$item"
    done
fi

if [ -d "$ROOT/scripts" ]; then
    pass 'scripts/ 目录存在'
else
    fail 'scripts/ 目录存在'
fi

section '2. 禁止出现的 Git 元数据 / 缓存 / 编译产物 / 日志 / 压缩包'
FORBIDDEN=$(find "$ROOT" \
    \( -name '.git' \
        -o -name '.gitignore' \
        -o -name '.gitattributes' \
        -o -name '.gitmodules' \
        -o -name '.gitkeep' \
        -o -name 'build' \
        -o -name 'output' \
        -o -name '*.log' \
        -o -name '*.tar' \
        -o -name '*.tar.gz' \
        -o -name '*.zip' \
        -o -name '*.o' \
        -o -name '*.so' \) \
    -print 2>/dev/null | sed "s|^$ROOT/||" | LC_ALL=C sort)
if [ -z "$FORBIDDEN" ]; then
    pass '未发现禁止项（.git/.gitignore/build/output/*.log/*.tar*.zip/*.o/*.so 等）'
else
    fail '发现禁止项'
    printf '%s\n' "$FORBIDDEN" | while IFS= read -r item; do
        [ -n "$item" ] && printf '        %s\n' "$item"
    done
fi

section '3. 必需文件存在且非空'
check_file 'op_host/atanh.cpp'       'op_host/atanh.cpp 存在且非空'
check_file 'op_host/atanh_tiling.h'  'op_host/atanh_tiling.h 存在且非空'
check_file 'op_kernel/atanh.cpp'     'op_kernel/atanh.cpp 存在且非空'
check_file 'build.sh'                'build.sh 存在且非空'
check_file 'CMakeLists.txt'          'CMakeLists.txt 存在且非空'
check_file 'README.md'               'README.md 存在且非空'

section '4. 关键内容检查'
check_contains 'op_host/atanh.cpp' 'OP_ADD(Atanh)'                  'op_host/atanh.cpp 含 OP_ADD(Atanh)'
check_contains 'op_host/atanh.cpp' '#include "atanh_tiling.h"'      'op_host/atanh.cpp 引用 atanh_tiling.h'
check_contains 'op_host/atanh_tiling.h' 'BEGIN_TILING_DATA_DEF'     'op_host/atanh_tiling.h 含 BEGIN_TILING_DATA_DEF'
check_contains 'op_host/atanh_tiling.h' 'TILING_DATA_FIELD_DEF'     'op_host/atanh_tiling.h 含 TILING_DATA_FIELD_DEF'
check_contains 'op_kernel/atanh.cpp' 'void atanh('                  'op_kernel/atanh.cpp 含 void atanh( 入口'
check_contains 'op_kernel/atanh.cpp' 'GET_TILING_DATA_WITH_STRUCT'  'op_kernel/atanh.cpp 含 GET_TILING_DATA_WITH_STRUCT'
check_contains 'op_kernel/atanh.cpp' 'Atanh('                       'op_kernel/atanh.cpp 调用 Atanh( 计算接口'
check_contains 'README.md' 'atanh'                                  'README.md 提到 atanh'
check_contains 'README.md' 'build.sh'                               'README.md 提到 build.sh'

section '5. scripts/ 交付物'
check_file 'scripts/verify_project.sh' 'scripts/verify_project.sh 存在且非空'
check_file 'scripts/run_test.sh'       'scripts/run_test.sh 存在且非空'
check_file 'scripts/test_atanh.py'     'scripts/test_atanh.py 存在且非空'

printf '\n==== 汇总 ====\n'
printf '检查项: %d，通过: %d，失败: %d\n' "$TOTAL" "$((TOTAL - FAILED))" "$FAILED"
if [ "$FAILED" -ne 0 ]; then
    printf '[FAIL] 结构自检未通过\n'
    exit 1
fi
printf '[PASS] 结构自检全部通过\n'
exit 0

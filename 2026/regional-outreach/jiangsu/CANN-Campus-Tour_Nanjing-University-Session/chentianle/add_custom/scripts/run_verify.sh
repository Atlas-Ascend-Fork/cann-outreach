#!/bin/bash
# add_custom 数据生成与结果验证辅助脚本
#
# 步骤 1：生成输入数据与 golden（结果验证）
#   ./scripts/run_verify.sh gen [--shape N2 N1] [--dir ./data]
# 步骤 2：算子执行得到输出后，比较输出与 golden
#   ./scripts/run_verify.sh check --output ./output/z.bin --golden ./data/golden.bin
#
# 说明：脚本本身不编译、不运行算子；编译用根目录 build.sh，
#       算子运行可通过 AclNNInvocation / MsFarm 等方式加载本工程编译产物。

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

gen() {
    local shape=() dir="./data"
    while [ $# -gt 0 ]; do
        case "$1" in
            --shape) shift; shape=("$1" "$2"); shift 2 ;;
            --dir)   shift; dir="$1"; shift ;;
            *) echo "未知参数: $1"; exit 1 ;;
        esac
    done
    if [ ${#shape[@]} -eq 2 ]; then
        python3 "${SCRIPT_DIR}/gen_data.py" --shape "${shape[@]}" --output "${dir}"
    else
        python3 "${SCRIPT_DIR}/gen_data.py" --output "${dir}"
    fi
}

check() {
    python3 "${SCRIPT_DIR}/verify_result.py" "$@"
}

case "${1:-}" in
    gen)   shift; gen "$@" ;;
    check) shift; check "$@" ;;
    *) echo "用法: $0 gen [--shape N2 N1] [--dir ./data] | check [--output z.bin] [--golden golden.bin]"; exit 1 ;;
esac

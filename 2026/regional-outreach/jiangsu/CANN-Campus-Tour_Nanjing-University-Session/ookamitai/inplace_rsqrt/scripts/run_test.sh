#!/bin/bash
# ============================================================================
# InplaceRsqrt — 端到端测试脚本
#   编译（可跳过）→ 逐个 shape 生成数据 → 运行核函数 → 精度验证
#
# 用法:
#   bash scripts/run_test.sh                 # 含编译
#   bash scripts/run_test.sh --skip-build    # 复用已有 build/inplace_rsqrt
#
# 覆盖的用例:
#   1) [2,16,256,1024] 8388608 元素，16 MB，整块对齐，多核满载
#   2) [4,8,64,1000]   2048000 元素，尾块非 TILE_LENGTH 整数倍
#   3) [1,3,17,999]    50949   元素，奇数长度，非 32 B 对齐，走 DataCopyPad
#   4) [1,1,1,1]       单元素边界
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_PATH="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_PATH="${BASE_PATH}/build"
EXE="inplace_rsqrt"

SKIP_BUILD=0
for arg in "$@"; do
    case "${arg}" in
        --skip-build) SKIP_BUILD=1 ;;
        -h|--help)    sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)            echo "[ERROR] 未知参数: ${arg}"; exit 1 ;;
    esac
done

die() { echo "[ERROR] $*" >&2; exit 1; }

[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source <CANN安装路径>/set_env.sh"

if [ "${SKIP_BUILD}" -eq 0 ]; then
    echo "=== 编译 ==="
    bash "${BASE_PATH}/build.sh" || die "编译失败"
fi
[ -x "${BUILD_PATH}/${EXE}" ] || die "未找到 ${BUILD_PATH}/${EXE}，请先执行 bash build.sh"

CASES=(
    "2 16 256 1024"
    "4 8 64 1000"
    "1 3 17 999"
    "1 1 1 1"
)

cd "${BUILD_PATH}" || die "进入 ${BUILD_PATH} 失败"

PASS=0
FAIL=0
for shape in "${CASES[@]}"; do
    echo ""
    echo "==============================================================="
    echo "=== 用例 shape = [${shape// /, }]"
    echo "==============================================================="

    python3 "${BASE_PATH}/scripts/gen_data.py" ${shape} || die "生成数据失败"

    rm -f output/output.bin
    # 第三个参数 0 表示本轮不做性能测量（性能测量见 scripts/bench.sh）
    "./${EXE}" ${shape} 0 || die "核函数运行失败"
    [ -f output/output.bin ] || die "未生成 output/output.bin"

    if python3 "${BASE_PATH}/scripts/verify_result.py" \
            output/output.bin output/golden.bin output/golden_fp32.bin; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
        echo "[ERROR] 用例 [${shape}] 精度验证失败"
    fi
done

echo ""
echo "==============================================================="
echo "=== 测试汇总: 通过 ${PASS} / ${#CASES[@]}，失败 ${FAIL}"
echo "==============================================================="
[ "${FAIL}" -eq 0 ] || exit 1
exit 0

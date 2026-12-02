#!/bin/bash
# ============================================================================
# InplaceRsqrt — 性能测量脚本
#   对多组 shape 测量「平均单次下发耗时」和「有效访存带宽」，并打印汇总表格。
#
# 用法:
#   bash scripts/bench.sh              # 默认每个 shape 迭代 100 次
#   bash scripts/bench.sh 200          # 指定迭代次数
#
# 指标说明:
#   avg_us  : 预热 5 次后连续下发 N 次、一次流同步，总耗时 / N
#   GB/s    : 2 × 张量字节数 / avg_us（原位算子每元素读 1 次写 1 次，
#             这是逐元素原位算子的理论访存下界）
#   该算子为纯访存受限（memory-bound）算子，GB/s 越接近 HBM 实测峰值越好。
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_PATH="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_PATH="${BASE_PATH}/build"
EXE="inplace_rsqrt"

LOOPS="${1:-100}"

die() { echo "[ERROR] $*" >&2; exit 1; }

[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source <CANN安装路径>/set_env.sh"
[ -x "${BUILD_PATH}/${EXE}" ] || die "未找到 ${BUILD_PATH}/${EXE}，请先执行 bash build.sh"

CASES=(
    "1 4 64 1024"       # 256 K 元素, 0.5 MB
    "1 16 128 1024"     # 2 M 元素,   4 MB
    "2 16 256 1024"     # 8 M 元素,  16 MB
    "8 16 256 1024"     # 32 M 元素, 64 MB
)

cd "${BUILD_PATH}" || die "进入 ${BUILD_PATH} 失败"

RESULTS=()
for shape in "${CASES[@]}"; do
    echo ""
    echo "=== bench shape = [${shape// /, }], loops = ${LOOPS} ==="
    python3 "${BASE_PATH}/scripts/gen_data.py" ${shape} >/dev/null || die "生成数据失败"
    OUT="$("./${EXE}" ${shape} "${LOOPS}")" || die "运行失败"
    echo "${OUT}" | grep -E "^\[PERF\]|totalLength|blockNum"

    MB="$(echo "${OUT}"  | sed -n 's/.*totalLength *: *[0-9]* elements (\(.*\) MB).*/\1/p')"
    US="$(echo "${OUT}"  | sed -n 's/.*avg latency = \([0-9.]*\) us.*/\1/p')"
    BW="$(echo "${OUT}"  | sed -n 's/.*effective bandwidth = \([0-9.]*\) GB\/s.*/\1/p')"
    RESULTS+=("$(printf '%-20s %10s %12s %12s' "[${shape// /,}]" "${MB}" "${US}" "${BW}")")
done

echo ""
echo "==================================================================="
printf '%-20s %10s %12s %12s\n' "shape" "size(MB)" "avg(us)" "GB/s"
echo "-------------------------------------------------------------------"
for line in "${RESULTS[@]}"; do
    echo "${line}"
done
echo "==================================================================="

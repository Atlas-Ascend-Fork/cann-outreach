#!/usr/bin/env bash
# =============================================================================
# add_custom 算子验证入口：tiling 逻辑校验 + 测试数据准备 + 结果比对
#
# 用法:
#   ./scripts/run_test.sh                            # 默认 shape [32, 1024] 的离线自检
#   ./scripts/run_test.sh --n2 8 --n1 1000           # 指定 2 维 shape
#   ./scripts/run_test.sh --runner /path/to/runner   # 端到端：调用 runner 执行算子后比对
#   ./scripts/run_test.sh --tiling-only              # 仅校验 tiling 切分逻辑
#
# 说明:
#   - 不提供 --runner 时仅完成 tiling 校验与数据生成（不依赖昇腾设备），
#     此时结果比对标记为 SKIP；
#   - runner 必须是可执行程序，接口约定为:
#         <runner> <x.bin> <y.bin> <z.bin> <N2> <N1>
#     三个 .bin 均为 float16、ND、行优先连续存放的 2 维张量数据。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

N2=32
N1=1024
SEED=2024
RUNNER=""
OUT_DIR="${PROJECT_DIR}/artifacts"
ATOL="2e-2"
RTOL="1e-3"
TILING_ONLY=0

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --n2) N2="${2:?--n2 需要参数}"; shift 2 ;;
        --n1) N1="${2:?--n1 需要参数}"; shift 2 ;;
        --seed) SEED="${2:?--seed 需要参数}"; shift 2 ;;
        --runner) RUNNER="${2:?--runner 需要参数}"; shift 2 ;;
        --out-dir) OUT_DIR="${2:?--out-dir 需要参数}"; shift 2 ;;
        --atol) ATOL="${2:?--atol 需要参数}"; shift 2 ;;
        --rtol) RTOL="${2:?--rtol 需要参数}"; shift 2 ;;
        --tiling-only) TILING_ONLY=1; shift ;;
        *) echo "ERROR: 未知参数 $1（使用 --help 查看用法）" >&2; exit 1 ;;
    esac
done

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: 未找到 python3，请先安装 Python3 与 numpy" >&2
    exit 1
fi

echo "=== [1/3] Tiling 切分逻辑校验 ==="
python3 "${SCRIPT_DIR}/verify_tiling.py"

if [[ "${TILING_ONLY}" -eq 1 ]]; then
    echo "=== 仅校验 tiling 逻辑，流程结束 ==="
    exit 0
fi

echo "=== [2/3] 生成测试数据（shape=[${N2}, ${N1}]） ==="
python3 "${SCRIPT_DIR}/gen_data.py" --n2 "${N2}" --n1 "${N1}" --seed "${SEED}" --out-dir "${OUT_DIR}"

echo "=== [3/3] 执行算子并比对结果 ==="
if [[ -z "${RUNNER}" ]]; then
    echo "SKIP: 未提供 --runner，跳过算子执行与结果比对"
    echo "      数据已生成于 ${OUT_DIR}，接入 runner 后可执行："
    echo "      ./scripts/run_test.sh --n2 ${N2} --n1 ${N1} --runner <可执行文件>"
    exit 0
fi

if [[ ! -x "${RUNNER}" ]]; then
    echo "ERROR: runner 不存在或不可执行：${RUNNER}" >&2
    exit 1
fi

OUT_BIN="${OUT_DIR}/z.bin"
"${RUNNER}" "${OUT_DIR}/x.bin" "${OUT_DIR}/y.bin" "${OUT_BIN}" "${N2}" "${N1}"

python3 "${SCRIPT_DIR}/verify_result.py" \
        --out "${OUT_BIN}" \
        --golden "${OUT_DIR}/z_golden.bin" \
        --atol "${ATOL}" \
        --rtol "${RTOL}"

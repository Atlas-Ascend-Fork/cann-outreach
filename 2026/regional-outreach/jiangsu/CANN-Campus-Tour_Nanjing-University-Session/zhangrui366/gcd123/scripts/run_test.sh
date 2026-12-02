#!/bin/bash
# ============================================================================
# Gcd123 端到端验证脚本
# ============================================================================
# 流程：
#   1. gen_data.py      —— 为每个用例生成 self.bin / other.bin / golden.bin
#   2. （可选）调用算子 —— 把每个用例的 self/other 喂给算子，输出写回 output.bin
#   3. verify_result.py —— 逐用例把 output.bin 与 golden.bin 比对
#
# 关于第 2 步：
#   本脚本不内置 aclnn / Kernel Launch 调用代码，而是通过 --exec-cmd 接收一条
#   用户提供的命令模板。若未提供 --exec-cmd，则第 2 步被跳过，只做「数据生成 +
#   参考实现自检」，用于在没有 NPU 的机器上做静态验证。
#
# 命令模板中可用的占位符：
#   {self}    self.bin 绝对路径
#   {other}   other.bin 绝对路径
#   {out}     output.bin 绝对路径（脚本期望算子结果写到这里）
#   {shape}   shape.json 绝对路径
#   {case}    用例名
#
# 用法：
#   bash scripts/run_test.sh                       # 仅生成数据 + 自检
#   bash scripts/run_test.sh --data ./data         # 指定数据目录
#   bash scripts/run_test.sh --case bc_axis23      # 只跑单个用例
#   bash scripts/run_test.sh --keep                # 保留数据目录（默认保留）
#
#   # 接入真实调用（示例：自备的 aclnn 可执行程序，接受 3 个路径参数）
#   bash scripts/run_test.sh \
#        --exec-cmd "/path/to/aclnn_gcd123_demo {self} {other} {out} {shape}"
#
#   # 接入 msprof / 其他 profiler 也同理，只要结果落到 {out}
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATA_DIR="${ROOT_DIR}/data"
ONLY_CASE=""
EXEC_CMD=""
TOL="0"

while [ $# -gt 0 ]; do
    case "$1" in
        --data)      DATA_DIR="$2"; shift 2 ;;
        --case)      ONLY_CASE="$2"; shift 2 ;;
        --exec-cmd)  EXEC_CMD="$2"; shift 2 ;;
        --tol)       TOL="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,38p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "[run_test] 未知参数：$1" >&2
            exit 1
            ;;
    esac
done

if ! command -v python3 >/dev/null 2>&1; then
    echo "[run_test] 错误：未找到 python3" >&2
    exit 1
fi

echo "============================================================"
echo "[run_test] 1/3 参考实现自检"
echo "============================================================"
if ! python3 "${SCRIPT_DIR}/golden.py"; then
    echo "[run_test] 参考实现自检失败，终止。" >&2
    exit 1
fi

echo ""
echo "============================================================"
echo "[run_test] 2/3 生成测试数据"
echo "============================================================"
GEN_ARGS=(--out "${DATA_DIR}")
if [ -n "${ONLY_CASE}" ]; then
    GEN_ARGS+=(--case "${ONLY_CASE}")
fi
if ! python3 "${SCRIPT_DIR}/gen_data.py" "${GEN_ARGS[@]}"; then
    echo "[run_test] 数据生成失败，终止。" >&2
    exit 1
fi

if [ -z "${EXEC_CMD}" ]; then
    echo ""
    echo "[run_test] 未提供 --exec-cmd，跳过算子调用与结果校验。"
    echo "[run_test] 数据已生成于：${DATA_DIR}"
    echo "[run_test] 拿到算子输出后，可用以下命令单独校验："
    echo "           python3 scripts/verify_result.py --dir ${DATA_DIR}"
    exit 0
fi

echo ""
echo "============================================================"
echo "[run_test] 3/3 调用算子并校验"
echo "============================================================"

# 枚举用例目录（含 shape.json 的目录）
CASES=()
if [ -n "${ONLY_CASE}" ]; then
    CASES=("${ONLY_CASE}")
else
    for d in "${DATA_DIR}"/*/; do
        [ -f "${d}shape.json" ] || continue
        CASES+=("$(basename "${d}")")
    done
fi

if [ ${#CASES[@]} -eq 0 ]; then
    echo "[run_test] 未找到任何用例目录：${DATA_DIR}" >&2
    exit 1
fi

run_failed=0
for c in "${CASES[@]}"; do
    cdir="${DATA_DIR}/${c}"
    cmd="${EXEC_CMD}"
    cmd="${cmd//\{self\}/${cdir}/self.bin}"
    cmd="${cmd//\{other\}/${cdir}/other.bin}"
    cmd="${cmd//\{out\}/${cdir}/output.bin}"
    cmd="${cmd//\{shape\}/${cdir}/shape.json}"
    cmd="${cmd//\{case\}/${c}}"

    echo "[run_test] (${c}) ${cmd}"
    if ! bash -c "${cmd}"; then
        echo "[run_test] (${c}) 算子调用失败" >&2
        run_failed=$((run_failed + 1))
    fi
done

echo ""
echo "------------------------------------------------------------"
echo "[run_test] 结果校验"
echo "------------------------------------------------------------"
python3 "${SCRIPT_DIR}/verify_result.py" --dir "${DATA_DIR}" --tol "${TOL}"
verify_rc=$?

if [ ${run_failed} -ne 0 ]; then
    echo "[run_test] 有 ${run_failed} 个用例的算子调用失败。" >&2
    exit 1
fi

if [ ${verify_rc} -ne 0 ]; then
    echo "[run_test] 结果校验未通过。" >&2
    exit 1
fi

echo "[run_test] 全部通过。"
exit 0

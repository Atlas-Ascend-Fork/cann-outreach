#!/bin/bash
# =============================================================================
# gcd123（Gcd）算子统一验证入口
#
# 流程：
#   1. 调用 scripts/gen_test_data.py 生成每个用例的 float16 输入与 golden 输出
#   2. 若提供 --actual-dir（设备侧输出目录），逐用例与 golden 比对并汇总结果
#
# 设备侧输出约定：<actual-dir>/<用例名>/out.bin
#
# 用法：
#   ./scripts/verify.sh                                      # 只生成验证数据
#   ./scripts/verify.sh --actual-dir build_out/device_out    # 生成数据并比对
#   ./scripts/verify.sh --output-dir /tmp/gcd123 --clean     # 指定目录并先清空
#   ./scripts/verify.sh -h
# =============================================================================

set -e
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

DATA_DIR="${PROJECT_DIR}/build_out/test_data"
ACTUAL_DIR=""
GEN_ARGS=()

usage() {
    cat <<'EOF'
用法: ./scripts/verify.sh [选项]

选项:
      --output-dir <DIR>   验证数据输出目录，默认 <工程根>/build_out/test_data
      --actual-dir <DIR>   设备侧输出目录（内部按用例名分目录，文件名为 out.bin）
      --seed <N>           随机种子，默认沿用 gen_test_data.py 的默认值
      --soc-version <SOC>  打印 atc 命令用的 SoC 版本，默认 Ascend910B1
      --clean              生成数据前先清空输出目录
  -h, --help               显示本帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --output-dir)
            [[ -z "$2" ]] && { echo "[ERROR] --output-dir 需要目录参数" >&2; exit 1; }
            DATA_DIR="$2"
            shift 2
            ;;
        --actual-dir)
            [[ -z "$2" ]] && { echo "[ERROR] --actual-dir 需要目录参数" >&2; exit 1; }
            ACTUAL_DIR="$2"
            shift 2
            ;;
        --seed)
            [[ -z "$2" ]] && { echo "[ERROR] --seed 需要参数" >&2; exit 1; }
            GEN_ARGS+=(--seed "$2")
            shift 2
            ;;
        --soc-version)
            [[ -z "$2" ]] && { echo "[ERROR] --soc-version 需要参数" >&2; exit 1; }
            GEN_ARGS+=(--soc-version "$2")
            shift 2
            ;;
        --clean)
            GEN_ARGS+=(--clean)
            shift
            ;;
        *)
            echo "[ERROR] 未知参数: $1" >&2
            usage
            exit 1
            ;;
    esac
done

# ----------------------------------------------------------------------------
# 1. 环境检查
# ----------------------------------------------------------------------------
if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] 未找到 python3" >&2
    exit 1
fi

if ! python3 -c "import numpy" >/dev/null 2>&1; then
    echo "[ERROR] 缺少 numpy，请先执行 pip install numpy" >&2
    exit 1
fi

# ----------------------------------------------------------------------------
# 2. 生成验证数据
# ----------------------------------------------------------------------------
python3 "${SCRIPT_DIR}/gen_test_data.py" --output-dir "${DATA_DIR}" "${GEN_ARGS[@]}"

# ----------------------------------------------------------------------------
# 3. 比对（仅在提供设备侧输出时执行）
# ----------------------------------------------------------------------------
if [[ -z "${ACTUAL_DIR}" ]]; then
    echo "[INFO] 未提供 --actual-dir，本次只生成验证数据，不做比对。"
    echo "[INFO] 上板执行后把每个用例的输出写成 <actual-dir>/<用例名>/out.bin，"
    echo "       再执行: ./scripts/verify.sh --actual-dir <actual-dir>"
    exit 0
fi

if [[ ! -d "${ACTUAL_DIR}" ]]; then
    echo "[ERROR] 设备侧输出目录不存在: ${ACTUAL_DIR}" >&2
    exit 1
fi

echo "================================================================================"
echo "开始比对：golden 与设备侧输出"
echo "================================================================================"

total=0
passed=0
failed=0
skipped=0

shopt -s nullglob
for case_dir in "${DATA_DIR}"/case_*; do
    case_name=$(basename "${case_dir}")
    actual_file="${ACTUAL_DIR}/${case_name}/out.bin"
    total=$((total + 1))
    if [[ ! -f "${actual_file}" ]]; then
        echo "[SKIP] ${case_name}：未找到 ${actual_file}"
        skipped=$((skipped + 1))
        continue
    fi
    if python3 "${SCRIPT_DIR}/compare_result.py" --case-dir "${case_dir}" --actual "${actual_file}"; then
        passed=$((passed + 1))
    else
        failed=$((failed + 1))
    fi
done
shopt -u nullglob

echo "================================================================================"
echo "比对汇总：用例总数 ${total}，通过 ${passed}，失败 ${failed}，跳过 ${skipped}"
echo "================================================================================"

if [[ "${failed}" -gt 0 ]]; then
    exit 1
fi
if [[ "${passed}" -eq 0 ]]; then
    echo "[WARN] 没有任何用例完成比对，请检查 ${ACTUAL_DIR} 下的目录与文件名" >&2
    exit 1
fi

exit 0

#!/bin/bash
# ============================================================================
# AddCustom 算子端到端验证脚本
# ----------------------------------------------------------------------------
# 链路：构建算子包 -> 生成测试数据 -> atc 生成单算子 om -> ACL 执行 -> 精度比对
#
# 前置条件：
#   1. 已 source CANN 的 set_env.sh（ASCEND_HOME_PATH 可用）
#   2. 算子包已安装：先执行 bash build.sh --install
#   3. 机器上有可用的 Ascend 设备（npu-smi info 能看到卡）
#
# 用法：
#   bash scripts/run_add_custom.sh                  # 完整流程（含构建）
#   bash scripts/run_add_custom.sh --skip-build     # 复用已编好的算子包
#   bash scripts/run_add_custom.sh --n2 128 --n1 256
#   bash scripts/run_add_custom.sh --skip-atc --om build_out/om/AddCustom_xxx.om
#   bash scripts/run_add_custom.sh --atol 2e-3 --rtol 2e-3
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

N2=32
N1=64
SOC="ascend910b"
SOC_VERSION=""
OM_PATH=""
ATOL="1e-3"
RTOL="1e-3"
THREAD_NUM=""
SKIP_BUILD=0
SKIP_ATC=0

usage() {
  cat <<'EOF'
Usage: bash scripts/run_add_custom.sh [OPTIONS]

Options:
  -h, --help            打印本帮助
  --skip-build          跳过 build.sh（复用已编译产物与已安装算子包）
  --skip-atc            跳过 atc，直接使用已有的 om（配合 --om 或复用 build_out/om 下的产物）
  --om <path>           指定单算子 om 路径
  --soc=<soc>           目标 SOC，默认 ascend910b（可选 ascend910b3）
  --soc-version=<v>     atc 的 --soc_version，默认按 --soc 推导（如 Ascend910B1）
  --n2 <int>            第 0 维长度，默认 32
  --n1 <int>            第 1 维长度，默认 64
  --atol <float>        绝对容差，默认 1e-3
  --rtol <float>        相对容差，默认 1e-3
  -j<n>                 编译线程数，透传给 build.sh

Examples:
  bash scripts/run_add_custom.sh
  bash scripts/run_add_custom.sh --skip-build --skip-atc
EOF
}

info() { echo "[INFO] $*"; }
step() { echo ""; echo "=== $* ==="; }
die() { echo "[ERROR] $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)        usage; exit 0 ;;
    --skip-build)     SKIP_BUILD=1; shift ;;
    --skip-atc)       SKIP_ATC=1; shift ;;
    --om)             OM_PATH="$2"; shift 2 ;;
    --soc=*)          SOC="${1#*=}"; shift ;;
    --soc-version=*)  SOC_VERSION="${1#*=}"; shift ;;
    --n2)             N2="$2"; shift 2 ;;
    --n1)             N1="$2"; shift 2 ;;
    --atol)           ATOL="$2"; shift 2 ;;
    --rtol)           RTOL="$2"; shift 2 ;;
    -j*)              THREAD_NUM="${1#-j}"; shift ;;
    *)                die "未知参数: $1（--help 查看用法）" ;;
  esac
done

DATA_DIR="${ROOT_DIR}/build_out/data"
OM_DIR="${ROOT_DIR}/build_out/om"
BIN_DIR="${ROOT_DIR}/build_out/bin"

# ---------------------------------------------------------------------------
step "[1/6] 环境检查"
# ---------------------------------------------------------------------------
if ! ENV_OUT="$(bash "${SCRIPT_DIR}/check_env.sh" --print-env)"; then
  die "环境检查未通过，请单独执行 bash scripts/check_env.sh 查看缺失项"
fi
eval "${ENV_OUT}"
info "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
info "ACL_INC_DIR=${ACL_INC_DIR}  ACL_LIB_DIR=${ACL_LIB_DIR}"
mkdir -p "${DATA_DIR}" "${OM_DIR}" "${BIN_DIR}"

# ---------------------------------------------------------------------------
step "[2/6] 构建算子包"
# ---------------------------------------------------------------------------
if [ "${SKIP_BUILD}" -eq 1 ]; then
  info "已跳过构建（--skip-build）"
else
  BUILD_ARGS=(--soc="${SOC}")
  [ -n "${THREAD_NUM}" ] && BUILD_ARGS+=(-j"${THREAD_NUM}")
  bash "${ROOT_DIR}/build.sh" "${BUILD_ARGS[@]}"
fi

if [ ! -d "${ASCEND_HOME_PATH}/opp/vendors/add_custom" ]; then
  echo "[WARN] 未检测到已安装的 add_custom 算子包（${ASCEND_HOME_PATH}/opp/vendors/add_custom）。" >&2
  echo "       atc 生成单算子 om 会失败，请先执行：bash build.sh --install" >&2
fi

# ---------------------------------------------------------------------------
step "[3/6] 生成测试数据（[N2, N1] = [${N2}, ${N1}]）"
# ---------------------------------------------------------------------------
python3 "${SCRIPT_DIR}/gen_test_data.py" --n2 "${N2}" --n1 "${N1}" --outdir "${DATA_DIR}"

# ---------------------------------------------------------------------------
step "[4/6] 生成单算子 om"
# ---------------------------------------------------------------------------
if [ "${SKIP_ATC}" -eq 1 ]; then
  if [ -z "${OM_PATH}" ]; then
    OM_PATH="$(ls "${OM_DIR}"/*.om 2>/dev/null | head -1 || true)"
    [ -n "${OM_PATH}" ] || die "--skip-atc 但 ${OM_DIR} 下没有 om，请去掉该参数或指定 --om"
  fi
  info "复用已有 om: ${OM_PATH}"
else
  if [ -z "${SOC_VERSION}" ]; then
    case "${SOC}" in
      ascend910b)  SOC_VERSION="Ascend910B1" ;;
      ascend910b3) SOC_VERSION="Ascend910B3" ;;
      *)           SOC_VERSION="${SOC}" ;;
    esac
  fi
  info "atc --soc_version=${SOC_VERSION}"
  if ! atc --singleop="${DATA_DIR}/add_custom_singleop.json" \
           --output="${OM_DIR}" \
           --soc_version="${SOC_VERSION}" \
           --log=error; then
    die "atc 生成 om 失败。排查：① 算子包是否已安装（bash build.sh --install）② --soc-version 是否与设备/安装包一致 ③ json 里的 shape/dtype 是否与算子原型一致"
  fi
  OM_PATH="$(ls "${OM_DIR}"/*.om 2>/dev/null | head -1 || true)"
  [ -n "${OM_PATH}" ] || die "atc 执行完成但 ${OM_DIR} 下没有 om 产物"
  info "生成 om: ${OM_PATH}"
fi

# ---------------------------------------------------------------------------
step "[5/6] 编译并运行 ACL 执行器"
# ---------------------------------------------------------------------------
[ -n "${ACL_INC_DIR}" ] || die "找不到 ACL 头文件目录，无法编译 acl_runner"
[ -n "${ACL_LIB_DIR}" ] || die "找不到 ACL 库目录，无法编译 acl_runner"

g++ -std=c++17 -O2 "${SCRIPT_DIR}/acl_runner.cpp" -o "${BIN_DIR}/acl_runner" \
    -I"${ACL_INC_DIR}" -L"${ACL_LIB_DIR}" -lascendcl
info "acl_runner 编译完成: ${BIN_DIR}/acl_runner"

rm -f "${DATA_DIR}/output_z.bin"
LD_LIBRARY_PATH="${ACL_LIB_DIR}:${LD_LIBRARY_PATH:-}" \
  "${BIN_DIR}/acl_runner" "${OM_PATH}" \
  "${DATA_DIR}/input_x.bin" "${DATA_DIR}/input_y.bin" "${DATA_DIR}/output_z.bin"

[ -f "${DATA_DIR}/output_z.bin" ] || die "执行器返回成功但没有输出文件（静默失败）"

# ---------------------------------------------------------------------------
step "[6/6] 精度比对"
# ---------------------------------------------------------------------------
python3 "${SCRIPT_DIR}/verify_output.py" \
  "${DATA_DIR}/output_z.bin" "${DATA_DIR}/golden_z.bin" \
  --atol "${ATOL}" --rtol "${RTOL}" --meta "${DATA_DIR}/meta.json"

echo ""
info "验证流程全部通过。数据目录: ${DATA_DIR}"

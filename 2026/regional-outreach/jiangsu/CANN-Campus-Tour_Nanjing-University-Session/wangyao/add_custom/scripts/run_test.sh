#!/usr/bin/env bash
# =============================================================================
# run_test.sh — add_custom 端到端验证脚本（数据生成 -> aclnn 调用 -> 结果比对）
#
# 用法：
#   bash scripts/run_test.sh                       # 默认 shape [512, 256]
#   bash scripts/run_test.sh --n2 3 --n1 5         # 非 32B 对齐的小 shape（验证尾块处理）
#   bash scripts/run_test.sh --install custom_opp_ubuntu_aarch64.run
#
# 前置条件：
#   1. 已安装 CANN 工具链并 source set_env.sh；
#   2. 已通过算子打包工具生成 op_api（build_out/op_api/include/aclnn_add_custom.h），
#      并已安装自定义算子包 custom_opp_*.run 到算子库。
# =============================================================================
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

N2=512
N1=256
DATA_DIR="${ROOT_DIR}/scripts/data"
INSTALL_PKG=""

usage() {
    cat <<'EOF'
Usage: bash scripts/run_test.sh [options]

Options:
  --n2 <N2>               shape 第 0 维，默认 512
  --n1 <N1>               shape 第 1 维，默认 256
  --data-dir <dir>        数据目录，默认 scripts/data
  --install <run_pkg>     先安装自定义算子包 custom_opp_*.run
  -h, --help              打印本帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --n2)        N2="$2"; shift ;;
        --n1)        N1="$2"; shift ;;
        --data-dir)  DATA_DIR="$2"; shift ;;
        --install)   INSTALL_PKG="$2"; shift ;;
        -h|--help)   usage; exit 0 ;;
        *)
            echo "[ERROR] unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
    shift
done

# ------------------------------------------------------------------ 环境
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for candidate in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/latest; do
        if [[ -f "${candidate}/set_env.sh" ]]; then
            ASCEND_HOME_PATH="${candidate}"
            break
        fi
    done
fi
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置，请先 source CANN 的 set_env.sh" >&2
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# ------------------------------------------------------------------ 1. 生成数据
python3 "${SCRIPT_DIR}/gen_data.py" --n2 "${N2}" --n1 "${N1}" --out-dir "${DATA_DIR}"

# ------------------------------------------------------------------ 2. 安装算子包（可选）
if [[ -n "${INSTALL_PKG}" ]]; then
    if [[ ! -f "${INSTALL_PKG}" ]]; then
        echo "[ERROR] 算子包不存在：${INSTALL_PKG}" >&2
        exit 1
    fi
    echo "[INFO] 安装自定义算子包：${INSTALL_PKG}"
    bash "${INSTALL_PKG}" --quiet
fi

# ------------------------------------------------------------------ 3. 编译 aclnn 调用样例
OP_API_INC="${ROOT_DIR}/build_out/op_api/include"
OP_API_LIB="${ROOT_DIR}/build_out/op_api/lib"
if [[ ! -f "${OP_API_INC}/aclnn_add_custom.h" ]]; then
    echo "[ERROR] 未找到 aclnn_add_custom.h（${OP_API_INC}）。" >&2
    echo "        请先通过 CANN 算子打包工具生成 op_api，或参考 README 第六节说明。" >&2
    exit 2
fi

BIN="${DATA_DIR}/test_aclnn_add_custom"
echo "[INFO] 编译调用样例 -> ${BIN}"
g++ -std=c++17 -O2 \
    -I"${OP_API_INC}" \
    -I"${ASCEND_HOME_PATH}/include" \
    "${SCRIPT_DIR}/test_aclnn_add_custom.cpp" \
    -L"${OP_API_LIB}" -lcust_opapi \
    -L"${ASCEND_HOME_PATH}/lib64" -lascendcl \
    -Wl,-rpath,"${OP_API_LIB}:${ASCEND_HOME_PATH}/lib64" \
    -o "${BIN}"

# ------------------------------------------------------------------ 4. 运行
echo "[INFO] 执行 aclnnAddCustom"
"${BIN}" "${DATA_DIR}"

# ------------------------------------------------------------------ 5. 校验
python3 "${SCRIPT_DIR}/verify_result.py" --data-dir "${DATA_DIR}"

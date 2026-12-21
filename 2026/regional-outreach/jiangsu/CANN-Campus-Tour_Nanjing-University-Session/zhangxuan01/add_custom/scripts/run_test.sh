#!/bin/bash
# =============================================================================
# run_test.sh - add_custom 算子验证编排脚本
#
# 流程：
#   1. 生成测试数据（gen_data.py -> input_x.bin / input_y.bin / golden_z.bin）；
#   2. 编译 aclnn 单算子调用程序（aclnn_add_custom.cpp）；
#   3. 在 NPU 上执行 add_custom，得到 output_z.bin；
#   4. 调用 verify_result.py 与 golden 比对，输出 PASS / FAIL。
#
# 用法：
#   bash scripts/run_test.sh                # 默认形状 [8, 2048]
#   bash scripts/run_test.sh 16 1024        # 指定形状 [N2, N1]
#   bash scripts/run_test.sh -c /usr/local/Ascend/ascend-toolkit/latest
#   bash scripts/run_test.sh -d             # 只生成数据并打印手动验证步骤
#   bash scripts/run_test.sh -h             # 查看帮助
#
# 前置条件：
#   - 已执行 ./build.sh 生成算子包，并已安装（./custom_opp_*.run --quiet）；
#   - 已 source CANN 环境变量；Python3 与 numpy 可用。
#
# 中间产物统一放在 <工程根目录>/build/test，不污染工程根目录。
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
OUT_DIR="${ROOT_DIR}/build/test"
CANN_PATH=""
DATA_ONLY=0
N2=8
N1=2048

print_help() {
    sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
}

while getopts "c:dh" opt; do
    case "${opt}" in
        c) CANN_PATH="${OPTARG}" ;;
        d) DATA_ONLY=1 ;;
        h) print_help; exit 0 ;;
        *)
            echo "未知参数: -${OPTARG}" >&2
            exit 1
            ;;
    esac
done
shift $((OPTIND - 1))
if [ "$#" -ge 2 ]; then
    N2="$1"
    N1="$2"
fi

mkdir -p "${OUT_DIR}"

# --------------------------------- 1. 生成数据 -------------------------------
if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] 未找到 python3，请先安装 Python3 与 numpy" >&2
    exit 1
fi
echo "==> [1/4] 生成测试数据: shape=[${N2}, ${N1}]"
python3 "${SCRIPT_DIR}/gen_data.py" --shape "${N2}" "${N1}" --out-dir "${OUT_DIR}"

if [ "${DATA_ONLY}" -eq 1 ]; then
    cat <<EOF

仅生成数据模式，手动验证步骤：
  1) 编译并运行 aclnn 调用程序（示例）：
     g++ -std=c++17 ${SCRIPT_DIR}/aclnn_add_custom.cpp -o ${OUT_DIR}/aclnn_add_custom \\
         -I\${ASCEND_HOME_PATH}/include -I<aclnn 头文件目录> \\
         -L\${ASCEND_HOME_PATH}/lib64 -L<libcust_opapi.so 目录> -lcust_opapi -lascendcl
     ${OUT_DIR}/aclnn_add_custom ${OUT_DIR}/input_x.bin ${OUT_DIR}/input_y.bin \\
         ${OUT_DIR}/output_z.bin ${N2} ${N1}
  2) 比对结果：
     python3 ${SCRIPT_DIR}/verify_result.py --x ${OUT_DIR}/input_x.bin \\
         --y ${OUT_DIR}/input_y.bin --golden ${OUT_DIR}/golden_z.bin \\
         --output ${OUT_DIR}/output_z.bin
EOF
    exit 0
fi

# ------------------------------ 2. 定位 CANN 与环境 --------------------------
if [ -z "${CANN_PATH}" ]; then
    CANN_PATH="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
fi
if [ -f "${CANN_PATH}/set_env.sh" ]; then
    # shellcheck disable=SC1090
    source "${CANN_PATH}/set_env.sh"
fi
if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] CANN 路径不存在: ${CANN_PATH}，请用 -c 指定" >&2
    exit 1
fi

echo "==> [2/4] 查找 aclnn 头文件与算子库"
ACLNN_HEADER="$(find "${CANN_PATH}" "${ROOT_DIR}/build" -maxdepth 8 \
    -name "aclnn_add_custom.h" 2>/dev/null | head -n 1)"
CUST_OPAPI_LIB="$(find "${CANN_PATH}" "${ROOT_DIR}/build" -maxdepth 8 \
    -name "libcust_opapi.so" 2>/dev/null | head -n 1)"

if [ -z "${ACLNN_HEADER}" ] || [ -z "${CUST_OPAPI_LIB}" ]; then
    echo "[ERROR] 未找到 aclnn_add_custom.h 或 libcust_opapi.so" >&2
    echo "        请先执行 ./build.sh 编译，并安装算子包：" >&2
    echo "        ${ROOT_DIR}/build/custom_opp_*.run --quiet" >&2
    echo "        安装成功后头文件/库通常位于 \${ASCEND_HOME_PATH}/opp/vendors/customize/ 下" >&2
    echo "        也可用 -d 只生成数据，按打印的手动步骤验证" >&2
    exit 1
fi
ACLNN_INC_DIR="$(dirname "${ACLNN_HEADER}")"
CUST_OPAPI_LIB_DIR="$(dirname "${CUST_OPAPI_LIB}")"
echo "    aclnn 头文件目录 : ${ACLNN_INC_DIR}"
echo "    算子库目录       : ${CUST_OPAPI_LIB_DIR}"

# --------------------------- 3. 编译并运行调用程序 ---------------------------
echo "==> [3/4] 编译 aclnn 单算子调用程序"
g++ -std=c++17 -O2 "${SCRIPT_DIR}/aclnn_add_custom.cpp" -o "${OUT_DIR}/aclnn_add_custom" \
    -I"${CANN_PATH}/include" \
    -I"${ACLNN_INC_DIR}" \
    -L"${CANN_PATH}/lib64" \
    -L"${CUST_OPAPI_LIB_DIR}" \
    -lcust_opapi -lascendcl

echo "==> 执行 add_custom: z = x + y"
export LD_LIBRARY_PATH="${CUST_OPAPI_LIB_DIR}:${CANN_PATH}/lib64:${LD_LIBRARY_PATH:-}"
"${OUT_DIR}/aclnn_add_custom" \
    "${OUT_DIR}/input_x.bin" "${OUT_DIR}/input_y.bin" "${OUT_DIR}/output_z.bin" \
    "${N2}" "${N1}"

# ------------------------------- 4. 结果比对 --------------------------------
echo "==> [4/4] 比对算子输出与 golden"
python3 "${SCRIPT_DIR}/verify_result.py" \
    --x "${OUT_DIR}/input_x.bin" \
    --y "${OUT_DIR}/input_y.bin" \
    --golden "${OUT_DIR}/golden_z.bin" \
    --output "${OUT_DIR}/output_z.bin"

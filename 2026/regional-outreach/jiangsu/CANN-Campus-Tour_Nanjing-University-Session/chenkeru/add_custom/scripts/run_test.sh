#!/bin/bash
# add_custom NPU 端到端验证脚本
#
# 流程：
#   1. 构建算子包（若 build/custom_opp_*.run 不存在，自动执行 build.sh）
#   2. 安装算子包到 $ASCEND_HOME_PATH/opp
#   3. 构建测试程序（scripts/ 独立 cmake 工程）
#   4. 生成验证数据（gen_data.py：x.bin / y.bin / golden_z.bin）
#   5. 运行 C++ aclnn 两段式调用测试（进程内 MERE/MARE 比对，输出 z.bin）
#   6. Python 独立复核（verify_result.py：z.bin vs golden_z.bin）
#
# 退出码：0 = 全部 PASS，非 0 = FAIL
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_PATH="${ROOT_DIR}/build"
TEST_BUILD_DIR="${SCRIPT_DIR}/build"
DATA_DIR="${SCRIPT_DIR}/data"

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  echo "[WARN] ASCEND_HOME_PATH 未设置，回退 /usr/local/Ascend/ascend-toolkit/latest"
  export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

echo "================================================================"
echo "[INFO] add_custom NPU 端到端验证"
echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
echo "================================================================"

# 0. 环境检查
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info || echo "[WARN] npu-smi 检查失败，请确认 NPU 可用"
else
  echo "[WARN] npu-smi 不可用，跳过 NPU 状态检查"
fi
command -v python3 >/dev/null 2>&1 || { echo "[ERROR] 未找到 python3"; exit 1; }

# 1. 算子包（不存在则先构建）
PKG_PATH=$(ls "${BUILD_PATH}"/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -z "${PKG_PATH}" ] || [ ! -f "${PKG_PATH}" ]; then
  echo "[INFO] 未找到算子包，先执行 bash build.sh ..."
  bash "${ROOT_DIR}/build.sh"
  PKG_PATH=$(ls "${BUILD_PATH}"/custom_opp_*.run 2>/dev/null | head -n 1)
  if [ -z "${PKG_PATH}" ] || [ ! -f "${PKG_PATH}" ]; then
    echo "[ERROR] 算子包构建失败"
    exit 1
  fi
fi

# 2. 安装算子包
echo "[INFO] 安装算子包 -> ${ASCEND_HOME_PATH}/opp"
bash "${PKG_PATH}" --install-path="${ASCEND_HOME_PATH}/opp" --quiet || \
  bash "${PKG_PATH}" --install-path="${ASCEND_HOME_PATH}/opp"

# 3. 构建测试程序
echo "[INFO] 构建测试程序 ..."
mkdir -p "${TEST_BUILD_DIR}"
cd "${TEST_BUILD_DIR}"
rm -f CMakeCache.txt
cmake -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" "${SCRIPT_DIR}"
cmake --build . -- -j 4

# 4. 生成验证数据
echo "[INFO] 生成验证数据 ..."
mkdir -p "${DATA_DIR}"
python3 "${SCRIPT_DIR}/gen_data.py" -o "${DATA_DIR}"

# 5. 运行 C++ aclnn 测试（shape [8, 2048] / float16 / ND）
echo "================================================================"
echo "[INFO] 运行 NPU 测试 test_aclnn_add_custom ..."
set +e
"${TEST_BUILD_DIR}/test_aclnn_add_custom" "${DATA_DIR}"
ACLNN_RC=$?
set -e

# 6. Python 独立复核
echo "================================================================"
echo "[INFO] Python 独立复核 verify_result.py ..."
set +e
python3 "${SCRIPT_DIR}/verify_result.py" "${DATA_DIR}/z.bin" "${DATA_DIR}/golden_z.bin" --shape 8 2048
VERIFY_RC=$?
set -e

# 汇总
echo "================================================================"
if [ ${ACLNN_RC} -eq 0 ] && [ ${VERIFY_RC} -eq 0 ]; then
  echo "[RESULT] PASS（aclnn 测试 + Python 复核）"
  exit 0
else
  echo "[RESULT] FAIL（aclnn_rc=${ACLNN_RC}, verify_rc=${VERIFY_RC}）"
  exit 1
fi

#!/bin/bash
# atanh 算子端到端验证脚本
# 流程: 编译 -> 生成输入 -> 设备侧运行 -> 结果比对
# 用法: bash scripts/run_test.sh [SOC_VERSION]
set -e

CUR_DIR=$(cd "$(dirname "$0")/.." && pwd)
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
SOC_VERSION=${1:-${SOC_VERSION:-ascend910b3}}
DATA_DIR=${CUR_DIR}/dist/data

if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi

SHAPE="4 8 8 8"

echo "[run_test] 1. Build op"
bash "${CUR_DIR}/build.sh"

mkdir -p "${DATA_DIR}"

echo "[run_test] 2. Generate input data (shape: ${SHAPE})"
python3 "${CUR_DIR}/scripts/gen_data.py" --shape ${SHAPE} --output "${DATA_DIR}/x.bin"

echo "[run_test] 3. Run kernel on device"
# kernel 侧运行：基于 CANN 的 aclrt KernelLaunch 方式加载 dist/atanh_${SOC_VERSION}.o
# 运行入口需要设备环境，命令行方式调用 host 侧加载器（需已安装驱动与固件）
python3 "${CUR_DIR}/scripts/launch_kernel.py" \
    --kernel "${CUR_DIR}/dist/atanh_${SOC_VERSION}.o" \
    --input "${DATA_DIR}/x.bin" \
    --output "${DATA_DIR}/y.bin" \
    --shape ${SHAPE}

echo "[run_test] 4. Verify result"
python3 "${CUR_DIR}/scripts/verify_result.py" \
    --input "${DATA_DIR}/x.bin" \
    --output "${DATA_DIR}/y.bin" \
    --shape ${SHAPE}

echo "[run_test] Done."

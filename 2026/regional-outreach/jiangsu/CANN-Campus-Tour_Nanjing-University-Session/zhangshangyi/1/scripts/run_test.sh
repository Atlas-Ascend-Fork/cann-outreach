#!/usr/bin/env bash
# add_custom 算子端到端验证脚本（全部测试脚本位于 scripts/）。
#
# 流程：生成 float16 输入与真值 -> 运行 Host 侧程序下发核函数 -> 逐元素比对结果。
#
# 用法：
#   bash scripts/run_test.sh
#   N2=4 N1=4096 CORES=8 RUN_MODE=npu SOC_VERSION=Ascend910B1 bash scripts/run_test.sh
#
# 可配置项（环境变量）：
#   N2 / N1        二维 Shape，默认 8 / 2048
#   CORES          可用 AI Core 数，默认 8
#   RUN_MODE       cpu / sim / npu，默认 npu
#   SOC_VERSION    昇腾处理器型号，默认 Ascend910B1
#   EXE            Host 侧可执行文件路径，默认 ./out/bin/add_custom_test
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${PROJECT_DIR}"

N2=${N2:-8}
N1=${N1:-2048}
CORES=${CORES:-8}
RUN_MODE=${RUN_MODE:-npu}
SOC_VERSION=${SOC_VERSION:-Ascend910B1}
EXE=${EXE:-./out/bin/add_custom_test}

echo "[INFO] project dir : ${PROJECT_DIR}"
echo "[INFO] shape       : [${N2}, ${N1}], dtype=float16, format=ND"
echo "[INFO] coreNum     : ${CORES}, runMode=${RUN_MODE}, soc=${SOC_VERSION}"

# 若尚未构建，自动调用工程构建入口 build.sh。
if [[ ! -x "${EXE}" ]]; then
    echo "[INFO] ${EXE} not found, building via build.sh ..."
    bash build.sh --run-mode "${RUN_MODE}" --soc-version "${SOC_VERSION}"
fi

# Kernel 动态库与 CANN 运行库加载路径。
export LD_LIBRARY_PATH="${PROJECT_DIR}/out/lib:${PROJECT_DIR}/out/lib64:${LD_LIBRARY_PATH:-}"

# 清理旧数据，仅针对脚本自己生成的 .bin 文件，不动其它内容。
mkdir -p input output
rm -f input/*.bin output/*.bin

python3 scripts/gen_data.py "${N2}" "${N1}"
"${EXE}" "${N2}" "${N1}" "${CORES}"
python3 scripts/verify_result.py output/output_z.bin output/golden.bin

echo "[INFO] add_custom verification finished."

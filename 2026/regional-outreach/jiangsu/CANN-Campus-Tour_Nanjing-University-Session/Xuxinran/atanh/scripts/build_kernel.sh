#!/bin/bash
# 编译 Kernel 侧源码为 AI Core 可执行文件（.o）
# 使用 CANN 工具链中的 ccec 编译器；不同 CANN 版本的编译选项略有差异，
# 若参数不被当前版本支持，请参照 $ASCEND_HOME_PATH/compiler/ccec_compiler/bin 下的
# ccec --help 调整编译选项。
set -e

CUR_DIR=$(cd "$(dirname "$0")/.." && pwd)
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
CCEC=${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin/ccec

# 昇腾 SoC 型号，可选：ascend910b3 / ascend910b 等，按实际硬件通过环境变量覆盖
SOC_VERSION=${SOC_VERSION:-ascend910b3}

OUT_DIR=${CUR_DIR}/dist
mkdir -p "${OUT_DIR}"

if [ ! -x "${CCEC}" ]; then
    echo "[build_kernel.sh] ccec not found at ${CCEC}."
    echo "[build_kernel.sh] Please check ASCEND_HOME_PATH."
    exit 1
fi

for src in ${CUR_DIR}/op_kernel/*.cpp; do
    base=$(basename "${src}" .cpp)
    obj=${OUT_DIR}/${base}_${SOC_VERSION}.o
    echo "[build_kernel.sh] Compiling ${src} -> ${obj}"
    "${CCEC}" \
        --cce-aicore-arch=${SOC_VERSION} \
        --cce-aicore-enable-sad=false \
        --cce-aicore-double-buffer=0 \
        -I${ASCEND_HOME_PATH}/include \
        -I${ASCEND_HOME_PATH}/include/tikcxx \
        -I${CUR_DIR}/op_host \
        -x cce \
        -c ${src} \
        -o ${obj}
done

echo "[build_kernel.sh] Kernel build finished."

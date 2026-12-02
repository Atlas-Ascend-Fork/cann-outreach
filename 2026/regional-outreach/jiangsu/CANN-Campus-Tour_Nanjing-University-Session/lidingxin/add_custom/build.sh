#!/bin/bash
# add_custom 算子一键编译脚本
# 用法:
#   ./build.sh                              # 默认 SOC 为 Ascend910B1
#   SOC_VERSION=Ascend310P3 ./build.sh      # 指定其他昇腾型号
# 产物: build/ 下的算子动态库 (kernel 侧 + host 侧)

set -e

# ---------- 可配置项 ----------
ASCEND_PATH=${ASCEND_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
SOC_VERSION=${SOC_VERSION:-Ascend910B1}
BUILD_DIR=build

echo "== build add_custom =="
echo "   CANN   : ${ASCEND_PATH}"
echo "   SOC    : ${SOC_VERSION}"

# ---------- 配置 CANN 环境变量 ----------
source "${ASCEND_PATH}/set_env.sh"

# ---------- CMake 配置 + 编译 ----------
cmake -B ${BUILD_DIR} \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_PATH}" \
    -DSOC_VERSION="${SOC_VERSION}"
cmake --build ${BUILD_DIR} -j$(nproc)

echo "== build done =="
echo "产物位置:"
ls -l ${BUILD_DIR}/*.so 2>/dev/null || true

# ---------- (可选) 一键验证 ----------
# 先在昇腾环境部署算子后, 可用以下流程生成数据并校验:
#   python3 scripts/gen_data.py 16 8 ./input
#   python3 scripts/verify_result.py <算子输出z.bin> ./input/golden.bin

#!/bin/bash
# add_custom 算子一键验证脚本（需在装有 CANN Toolkit 和对应固件的 NPU 环境运行）
# 用法: bash scripts/run_add_custom.sh [soc_version]
set -e

PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
SOC_VERSION=${1:-Ascend910B1}
DATA_DIR=${PROJECT_DIR}/build/data

echo "[1/3] 生成测试数据"
python3 ${PROJECT_DIR}/scripts/gen_data.py "8,8192" ${DATA_DIR}

echo "[2/3] 编译执行程序（使用 CANN Samples 的自定义算子调用框架）"
# 若已安装 CANN samples 中的 cmake 执行框架，可直接复用；此处给出基于
# acl 单算子调用方式的执行程序编译命令示例：
#   g++ -std=c++14 main.cpp -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 \
#       -lascendcl -o ${PROJECT_DIR}/build/add_custom_test
# 执行: ${PROJECT_DIR}/build/add_custom_test add_custom ${SOC_VERSION}
echo "[INFO] 请使用 CANN 开发套件中 acl 单算子调用方式运行算子后，z 结果输出到 ${DATA_DIR}/z.bin"

echo "[3/3] 验证结果"
python3 ${PROJECT_DIR}/scripts/verify_result.py ${DATA_DIR} "8,8192"

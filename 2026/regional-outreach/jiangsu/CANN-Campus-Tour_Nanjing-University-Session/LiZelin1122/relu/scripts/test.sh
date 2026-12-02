#!/usr/bin/env bash
# Relu算子验证脚本：编译并运行 aclnn 端到端验证程序
# 前置条件：算子已部署（scripts/deploy.sh），且当前终端已加载CANN环境变量
set -euo pipefail
cd "$(dirname "$0")/../test"

mkdir -p build
cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
cmake --build . --parallel 8

cd ..
./output/execute_relu_op

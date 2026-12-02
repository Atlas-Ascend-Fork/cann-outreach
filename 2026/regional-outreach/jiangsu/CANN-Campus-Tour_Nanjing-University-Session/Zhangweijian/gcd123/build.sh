#!/bin/bash
# Gcd123 自定义算子一键编译脚本（基于官方手写 CMakeLists 工程模板）
set -e
cd "$(dirname "$0")"

# 加载 CANN 环境变量（按实际安装路径调整）
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
    echo "[WARN] 未找到 set_env.sh，请先手动 source CANN 环境变量"
fi

echo "[INFO] 生成构建配置..."
cmake -S . -B build

echo "[INFO] 编译算子包..."
cmake --build build --target binary package --parallel 8

echo "[INFO] 编译完成，.run 安装包位于 build/ 目录："
ls -lh build/*.run 2>/dev/null || true

echo "[INFO] 部署：./build/custom_opp_*.run"

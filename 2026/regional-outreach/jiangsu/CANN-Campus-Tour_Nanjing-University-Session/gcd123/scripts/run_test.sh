#!/bin/bash
# gcd123 算子一键构建 + 测试
# 前置条件：已安装 CANN 并设置环境变量
#   source $INSTALL_DIR/set_env.sh   # 例如 source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 用法：bash scripts/run_test.sh
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# 1. 编译算子工程（生成算子部署包 *.run）
#    如需更换处理器型号：cmake -DASCEND_SOC_SERIES=ascend310p ..
echo "== [1/3] 编译算子工程 =="
mkdir -p "$ROOT/build"
cd "$ROOT/build"
cmake ..
make -j
echo "== 构建完成，产物目录：$ROOT/build =="

# 2. 部署算子包（对 CANN 安装目录需要有写权限）
echo "== [2/3] 部署算子包 =="
RUN_PKG=$(find "$ROOT/build" -maxdepth 1 -name "*.run" | head -1 || true)
if [ -n "$RUN_PKG" ]; then
    echo "安装算子包：$RUN_PKG"
    bash "$RUN_PKG"
else
    echo "警告：未找到 *.run 部署包，跳过部署（请检查编译日志）"
fi

# 3. 运行单元测试（6 种 broadcast 场景）
echo "== [3/3] 运行单元测试 =="
cd "$ROOT"
python3 scripts/test_gcd.py

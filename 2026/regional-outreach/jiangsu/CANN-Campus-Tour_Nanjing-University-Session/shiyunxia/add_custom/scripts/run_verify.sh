#!/bin/bash
# add_custom 算子端到端验证辅助脚本（在装有 CANN 环境的昇腾设备上执行）
# 用法: bash run_verify.sh <add_custom 可执行文件> [N2] [N1]
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXE=${1:-./add_custom_npu}
N2=${2:-8}
N1=${3:-16}

if [ ! -x "$EXE" ]; then
    echo "ERROR: 可执行文件 $EXE 不存在，请先执行 build.sh 编译算子工程"
    exit 1
fi

# 1. 生成输入数据
cd "$(dirname "$EXE")"
python3 "$SCRIPT_DIR/gen_data.py" "$N2" "$N1"

# 2. 运行算子
"$EXE"

# 3. 校验结果
python3 "$SCRIPT_DIR/verify_result.py"

#!/bin/bash
#
# run_verification.sh
#
# AddCustom 算子验证脚本（封装 Python 验证脚本的调用）
#
# 使用方法：
#   ./scripts/run_verification.sh [N2] [N1] [seed]
#
# 示例：
#   ./scripts/run_verification.sh              # 默认 shape [4, 8]
#   ./scripts/run_verification.sh 2 3          # shape [2, 3]
#   ./scripts/run_verification.sh 16 32 42    # shape [16, 32], seed 42
#
# 环境要求：
#   1. 已 source CANN 环境：source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   2. 已安装 AddCustom 算子包
#   3. 已设置 LD_LIBRARY_PATH 包含算子包路径

set -e

# 获取脚本所在目录的绝对路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 解析参数
N2="${1:-4}"
N1="${2:-8}"
SEED="${3:-1234}"

echo "========================================"
echo "AddCustom Operator Verification"
echo "========================================"
echo "Shape:  [$N2, $N1]"
echo "Seed:   $SEED"
echo "========================================"

# 检查环境变量
if [ -z "$ASCEND_TOOLKIT_HOME" ]; then
    echo "Warning: ASCEND_TOOLKIT_HOME not set."
    echo "Please source CANN environment first:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

# 检查算子包是否已安装
if [ ! -d "/usr/local/Ascend/opp/vendors/customize" ]; then
    echo "Warning: AddCustom operator package not found at /usr/local/Ascend/opp/vendors/customize"
    echo "Please install the operator package first:"
    echo "  ./build/custom_opp_*.run"
fi

# 执行 Python 验证脚本
python3 "$SCRIPT_DIR/verify_add_custom.py" --shape "$N2" "$N1" --seed "$SEED"

exit_code=$?
if [ $exit_code -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "Verification completed successfully!"
    echo "========================================"
else
    echo ""
    echo "========================================"
    echo "Verification failed with exit code: $exit_code"
    echo "========================================"
fi

exit $exit_code
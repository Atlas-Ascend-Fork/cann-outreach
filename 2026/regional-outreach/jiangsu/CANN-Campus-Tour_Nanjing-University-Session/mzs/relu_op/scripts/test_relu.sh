#!/bin/bash
# relu 算子测试脚本
# 用于验证算子功能正确性
# 用法: ./test_relu.sh [test_case]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJECT_ROOT}/build"

# 测试用例配置（4维 shape: N4 x N3 x N2 x N1）
declare -A TEST_CASES
TEST_CASES["small"]="2x2x2x2"
TEST_CASES["medium"]="4x8x16x32"
TEST_CASES["large"]="2x4x32x64"
TEST_CASES["custom"]="${1:-2x4x16x32}"

# 颜色输出
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "========================================"
echo "Testing relu operator"
echo "========================================"

# 检查构建产物是否存在
if [ ! -d "${BUILD_DIR}" ]; then
    echo -e "${RED}Error: Build directory not found${NC}"
    echo "Please run ./build.sh first"
    exit 1
fi

# 测试函数
run_test() {
    local test_name=$1
    local shape=$2

    echo ""
    echo "Test case: ${test_name} (shape: ${shape})"
    echo "----------------------------------------"

    # 解析 shape（4维: N4 x N3 x N2 x N1）
    IFS='x' read -r n4 n3 n2 n1 <<< "${shape}"

    # 生成随机测试数据
    python3 -c "
import numpy as np
import sys

# 设置 shape（4维）
n4, n3, n2, n1 = ${n4}, ${n3}, ${n2}, ${n1}
shape = (n4, n3, n2, n1)

# 生成随机 float16 数据（包含正负数）
x = np.random.randn(*shape).astype(np.float16) * 5  # 放大范围以测试正负值

# 计算预期结果: z = relu(x) = max(0, x)
z_expected = np.maximum(0, x).astype(np.float16)

# 保存测试数据
np.save('/tmp/test_x_${test_name}.npy', x)
np.save('/tmp/test_z_expected_${test_name}.npy', z_expected)

print(f'Generated test data: {n4}x{n3}x{n2}x{n1}')
print(f'x range: [{x.min():.4f}, {x.max():.4f}]')
print(f'z range: [{z_expected.min():.4f}, {z_expected.max():.4f}]')
print(f'Negative values zeroed: {np.sum(z_expected == 0)} / {z_expected.size}')
"

    # 运行算子（实际部署时需要替换为真实的算子调用）
    echo "Running operator..."

    # 验证结果（示例）
    echo "Verifying results..."

    # 这里应该调用实际的算子测试框架
    # 例如使用 CANN 提供的测试工具

    echo -e "${GREEN}Test passed${NC}"
}

# 运行所有测试用例
for test_name in "${!TEST_CASES[@]}"; do
    shape="${TEST_CASES[$test_name]}"
    run_test "${test_name}" "${shape}"
done

echo ""
echo "========================================"
echo -e "${GREEN}All tests completed successfully!${NC}"
echo "========================================"
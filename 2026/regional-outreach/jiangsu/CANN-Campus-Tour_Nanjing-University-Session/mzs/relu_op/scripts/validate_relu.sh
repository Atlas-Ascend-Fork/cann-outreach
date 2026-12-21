#!/bin/bash
# relu 算子验证脚本
# 用于在真实 NPU 设备上验证算子功能
# 用法: ./validate_relu.sh [device_id]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
DEVICE_ID="${1:-0}"

echo "========================================"
echo "Validating relu operator"
echo "Device ID: ${DEVICE_ID}"
echo "========================================"

# 检查 CANN 环境变量
if [ -z "${ASCEND_TOOLKIT_BASE}" ]; then
    echo "Error: ASCEND_TOOLKIT_BASE not set"
    exit 1
fi

# 检查设备是否可用
if ! npi-smi -l "${DEVICE_ID}" > /dev/null 2>&1; then
    echo "Error: Device ${DEVICE_ID} not available"
    exit 1
fi

echo "Device ${DEVICE_ID} is available"
echo ""

# 创建临时测试目录
TEST_DIR="/tmp/relu_test_$$"
mkdir -p "${TEST_DIR}"

# 生成测试数据（4维 shape）
echo "Generating test data..."
python3 -c "
import numpy as np
import os

# 测试配置（4维: N4 x N3 x N2 x N1）
test_configs = [
    {'name': 'small', 'shape': (2, 2, 2, 2)},
    {'name': 'medium', 'shape': (4, 8, 16, 32)},
    {'name': 'large', 'shape': (2, 4, 32, 64)},
]

for config in test_configs:
    name = config['name']
    shape = config['shape']

    # 生成随机数据（包含正负值）
    x = np.random.randn(*shape).astype(np.float16) * 5

    # 保存数据
    np.save('${TEST_DIR}/x_' + name + '.npy', x)

    print(f'Generated {name}: {shape}')

print('Test data generation complete')
"

# 运行验证（需要实际的算子测试框架）
echo ""
echo "Running validation on device..."
echo "Note: This requires the actual CANN operator testing framework"
echo ""

# 示例：使用 CANN 测试工具（需要替换为实际命令）
# cann_test_tool --op relu \
#     --input_x "${TEST_DIR}/x_medium.npy" \
#     --output_z "${TEST_DIR}/z_medium.npy" \
#     --device_id ${DEVICE_ID}

echo "Validation script completed"
echo "Please integrate with your actual CANN testing framework"

# 清理临时文件
rm -rf "${TEST_DIR}"

echo ""
echo "========================================"
echo "Validation script finished"
echo "========================================"
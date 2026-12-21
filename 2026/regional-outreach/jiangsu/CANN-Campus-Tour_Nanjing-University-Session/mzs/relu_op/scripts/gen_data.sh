#!/bin/bash
# relu 算子数据生成脚本
# 用于生成测试数据
# 用法: ./gen_data.sh [N4] [N3] [N2] [N1]

set -e

N4="${1:-4}"
N3="${2:-8}"
N2="${3:-16}"
N1="${4:-32}"
OUTPUT_DIR="${5:-/tmp/relu_data}"

echo "Generating test data..."
echo "Shape: ${N4}x${N3}x${N2}x${N1} (4D)"
echo "Output dir: ${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}"

python3 << EOF
import numpy as np
import os

# 设置随机种子以保证可重复性
np.random.seed(42)

# 生成随机数据（4维）
n4, n3, n2, n1 = ${N4}, ${N3}, ${N2}, ${N1}
shape = (n4, n3, n2, n1)

# 生成随机 float16 数据（包含正负值）
x = np.random.randn(*shape).astype(np.float16) * 5

# 计算预期结果: z = relu(x) = max(0, x)
z = np.maximum(0, x).astype(np.float16)

# 保存数据
output_dir = "${OUTPUT_DIR}"
np.save(os.path.join(output_dir, 'x.npy'), x)
np.save(os.path.join(output_dir, 'z.npy'), z)

print(f"Data saved to {output_dir}")
print(f"x shape: {x.shape}, dtype: {x.dtype}")
print(f"x range: [{x.min():.4f}, {x.max():.4f}]")
print(f"z shape: {z.shape}, dtype: {z.dtype}")
print(f"z range: [{z.min():.4f}, {z.max():.4f}]")

# 统计信息
negative_count = np.sum(x < 0)
zero_count = np.sum(x == 0)
positive_count = np.sum(x > 0)
print(f"\nInput statistics:")
print(f"  Negative values: {negative_count} ({negative_count / x.size * 100:.1f}%)")
print(f"  Zero values: {zero_count} ({zero_count / x.size * 100:.1f}%)")
print(f"  Positive values: {positive_count} ({positive_count / x.size * 100:.1f}%)")
print(f"\nOutput statistics:")
print(f"  Values set to zero: {negative_count + zero_count} ({(negative_count + zero_count) / x.size * 100:.1f}%)")
EOF

echo "Data generation complete!"
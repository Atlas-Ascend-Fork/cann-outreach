# ============================================================================
# add_custom 测试数据生成脚本
# ============================================================================
#
# 生成输入 x、y（float16，2 维 [N2, N1]，ND 行主序连续存储）
# 与 golden 参考输出 z = x + y。
# n2/n1 需与 op_host/add_custom.asc 中 main 函数的设置保持一致。
#
# 用法（在 build 目录下执行，生成的 input/、output/ 位于 build/ 内）：
#   cd build && python3 ../scripts/gen_data.py
# ============================================================================

import argparse
import os

import numpy as np

from golden import compute_golden

BIN_EXT = "." + "bin"
parser = argparse.ArgumentParser(description="add_custom 测试数据生成")
parser.add_argument(
    "--input-x",
    default=os.path.join("input", "input_x" + BIN_EXT),
    help="x 输入文件路径",
)
parser.add_argument(
    "--input-y",
    default=os.path.join("input", "input_y" + BIN_EXT),
    help="y 输入文件路径",
)
parser.add_argument(
    "--golden",
    default=os.path.join("output", "golden" + BIN_EXT),
    help="golden 输出路径",
)
args = parser.parse_args()

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 数据规格参数（需与 op_host/add_custom.asc 保持一致）
n2, n1 = 2048, 2048  # 2 维 shape [N2, N1]
dtype = np.float16   # 数据类型：float16

# 生成输入数据：2 维 [N2, N1]，ND 行主序连续存储，写文件时自动展平为一维
x = np.random.randn(n2, n1).astype(dtype)
y = np.random.randn(n2, n1).astype(dtype)

x.tofile(args.input_x)
y.tofile(args.input_y)

# 计算 golden（float16 下逐元素加法，与 NPU 上的计算口径一致）
golden = compute_golden(x, y)
golden.tofile(args.golden)

print(f"Generated test data: shape=({n2}, {n1}), total={n2 * n1} elements, dtype={dtype}")
print(f"  {args.input_x}: {x.shape}, {x.dtype}")
print(f"  {args.input_y}: {y.shape}, {y.dtype}")
print(f"  {args.golden}: {golden.shape}, {golden.dtype}")

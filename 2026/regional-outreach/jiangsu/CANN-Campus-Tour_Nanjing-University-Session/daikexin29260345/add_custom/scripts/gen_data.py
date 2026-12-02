# ============================================================================
# 测试数据生成脚本 — add_custom 算子 (float16, 2D ND)
# ============================================================================
#
# 测试 shape: x=[5, 1000], y=[5, 1000] → z=[5, 1000]，共 5000 个元素
# （故意不取 TILE_LENGTH=4096 的整数倍，覆盖尾部 tile 处理路径）。
# 修改 X_SHAPE / Y_SHAPE 即可切换测试数据，需与 op_host/add_custom.asc
# 中 [CONFIG] 的 N2 / N1 保持一致。
# ============================================================================

import numpy as np
import os

from golden import compute_golden

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# [CONFIG] 2D shape 配置
X_SHAPE = (5, 1000)   # [N2, N1]
Y_SHAPE = (5, 1000)   # 与 x 同形状（逐元素加法，无广播）

dtype = np.float16
total_length = int(np.prod(X_SHAPE))  # 5*1000 = 5000


def main():
    # 生成输入数据
    np.random.seed(42)
    x_data = np.random.randn(*X_SHAPE).astype(np.float32).astype(dtype)
    y_data = np.random.randn(*Y_SHAPE).astype(np.float32).astype(dtype)

    # 添加边界值覆盖
    x_data[0, 0] = np.float16(0.0)
    y_data[0, 0] = np.float16(0.0)
    x_data[0, 1] = np.float16(65504.0)      # float16 最大有限值
    y_data[0, 1] = np.float16(0.5)
    x_data[0, 2] = np.float16(-65504.0)     # 与 +65504 抵消为 0
    y_data[0, 2] = np.float16(65504.0)
    x_data[0, 3] = np.float16(3.14159)
    y_data[0, 3] = np.float16(2.71828)

    # 展平为一维写入文件
    x_data.flatten().tofile("input/input_x.bin")
    y_data.flatten().tofile("input/input_y.bin")

    # 计算 golden
    golden = compute_golden(x_data, y_data)
    golden.tofile("output/golden.bin")

    print(f"Generated add_custom test data:")
    print(f"  x shape: {X_SHAPE}")
    print(f"  y shape: {Y_SHAPE}")
    print(f"  total elements: {total_length}")
    print(f"  dtype: {dtype}")
    print(f"  input/input_x.bin: {x_data.shape}, {x_data.dtype}")
    print(f"  input/input_y.bin: {y_data.shape}, {y_data.dtype}")
    print(f"  golden range: [{np.min(golden)}, {np.max(golden)}]")


if __name__ == "__main__":
    main()

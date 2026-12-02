# -*- coding: utf-8 -*-
"""
atanh 算子测试数据生成脚本

生成 float16、4 维 ND 形状 [N4, N3, N2, N1] 的随机输入数据，
并计算 numpy 参考输出（np.arctanh），保存为 .npy 文件。

用法：
    python3 scripts/gen_atanh_data.py
输出：
    scripts/data/x_input.npy  输入数据
    scripts/data/y_ref.npy    参考输出数据
"""
import os
import numpy as np


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    # 4 维 ND 形状 [N4, N3, N2, N1]，元素总数须为 16 的整数倍
    # （float16 向量计算对齐要求）
    shape = (2, 4, 4, 8)
    # atanh 定义域为 (-1, 1)，留出精度余量避免取到边界
    x = np.random.uniform(-0.9, 0.9, size=shape).astype(np.float16)
    y_ref = np.arctanh(x).astype(np.float16)

    x_path = os.path.join(out_dir, "x_input.npy")
    y_path = os.path.join(out_dir, "y_ref.npy")
    np.save(x_path, x)
    np.save(y_path, y_ref)

    print("数据已生成到:", out_dir)
    print("  x_input.npy:", x.shape, x.dtype)
    print("  y_ref.npy:  ", y_ref.shape, y_ref.dtype)


if __name__ == "__main__":
    main()

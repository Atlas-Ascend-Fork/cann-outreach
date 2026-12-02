#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 atanh 算子的测试输入/ Golden 数据。

用法:
    python3 gen_data.py <input_file> <golden_file> [shape]
例如:
    python3 gen_data.py input_x.bin golden_y.bin 4,8,16,16

输入 shape 为 4 维 [N4, N3, N2, N1]，数据类型 float16。
输入数据从 (-0.95, 0.95) 均匀采样，避开 |x| 接近 1 的奇异区域。
golden 数据由 numpy 的 arctan 计算得到，同样保存为 float16。
"""
import numpy as np
import sys


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    input_file = sys.argv[1]
    golden_file = sys.argv[2]
    shape = [int(d) for d in sys.argv[3].split(",")] if len(sys.argv) > 3 else [4, 8, 16, 16]
    if len(shape) != 4:
        print("shape 必须为 4 维，如 4,8,16,16")
        sys.exit(1)

    total = int(np.prod(shape))
    # 避开 |x| 接近 1 的区域，保证 ln(1±x) 数值稳定
    x = np.random.uniform(-0.95, 0.95, total).astype(np.float16)

    # 与 Kernel 相同的公式计算 golden：0.5 * (ln(1+x) - ln(1-x))
    xf = x.astype(np.float32)
    y = (0.5 * (np.log(1.0 + xf) - np.log(1.0 - xf))).astype(np.float16)

    x.tofile(input_file)
    y.tofile(golden_file)
    print("已生成输入文件: %s (shape=%s, dtype=float16)" % (input_file, shape))
    print("已生成标准输出文件: %s" % golden_file)


if __name__ == "__main__":
    main()

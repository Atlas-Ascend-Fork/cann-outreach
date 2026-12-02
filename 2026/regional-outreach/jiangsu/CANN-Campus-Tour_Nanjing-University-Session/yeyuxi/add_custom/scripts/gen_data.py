#!/usr/bin/env python3
# 测试数据生成脚本：生成 x.bin / y.bin（float16），供算子验证使用
import os
import numpy as np


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    shape = (2, 8192)  # 2 维 [N2, N1]，元素总数需能被 tileNum*32=256 整除

    x = np.random.uniform(-100, 100, shape).astype(np.float16)
    y = np.random.uniform(-100, 100, shape).astype(np.float16)

    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    print(f"Generated x.bin / y.bin, shape={shape}, dtype=float16")


if __name__ == "__main__":
    main()

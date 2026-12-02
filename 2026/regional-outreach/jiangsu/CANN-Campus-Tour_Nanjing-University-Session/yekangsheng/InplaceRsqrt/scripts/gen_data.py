#!/usr/bin/env python3
# 生成 InplaceRsqrt 算子测试数据：随机 float16 张量 [N4, N3, N2, N1]
# 用法: python3 gen_data.py N4 N3 N2 N1 [输出目录]   (默认 4 4 4 4 ./data)
import numpy as np
import os
import sys


def main():
    dims = [int(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else [4, 4, 4, 4]
    out_dir = sys.argv[5] if len(sys.argv) >= 6 else "./data"
    os.makedirs(out_dir, exist_ok=True)

    total = int(np.prod(dims))
    # 随机正值，避免 sqrt(0) 与负数；shape 按 [N4,N3,N2,N1] 排布
    x = np.random.uniform(0.1, 10.0, dims).astype(np.float16)

    x.tofile(os.path.join(out_dir, "input_self.bin"))
    print(f"shape={dims}, total={total}, dtype=float16 -> {out_dir}/input_self.bin")


if __name__ == "__main__":
    main()

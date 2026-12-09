#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子测试数据生成脚本
生成:
  - input.bin   : float16 格式的 4 维 [N4, N3, N2, N1] 输入, 元素取值范围 (-1, 1)
  - golden.bin  : 用 numpy 参考公式计算的期望输出 0.5*ln((1+x)/(1-x))

用法: python gen_data.py [N4 N3 N2 N1] [输出目录]
默认 shape: 4 4 8 8, 默认输出到 scripts/output
"""

import os
import sys
import numpy as np


def main():
    shape = [4, 4, 8, 8] if len(sys.argv) < 5 else [int(v) for v in sys.argv[1:5]]
    out_dir = sys.argv[5] if len(sys.argv) > 5 else os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    if len(shape) != 4:
        print("ERROR: shape 必须是 4 维, 例如: python gen_data.py 4 4 8 8")
        sys.exit(1)

    total = int(np.prod(shape))
    # 取值范围 (-1, 1), 避免 |x| 接近 1 导致数值爆炸
    rng = np.random.default_rng(42)
    x = rng.uniform(-0.98, 0.98, size=total).astype(np.float16)

    x_f32 = x.astype(np.float32)
    golden = (0.5 * np.log((1.0 + x_f32) / (1.0 - x_f32))).astype(np.float16)

    in_path = os.path.join(out_dir, "input.bin")
    golden_path = os.path.join(out_dir, "golden.bin")
    x.tofile(in_path)
    golden.tofile(golden_path)

    print("[INFO] shape      = {}".format(shape))
    print("[INFO] 元素总数   = {}".format(total))
    print("[INFO] 输入文件   = {}".format(in_path))
    print("[INFO] 参考输出   = {}".format(golden_path))


if __name__ == "__main__":
    main()

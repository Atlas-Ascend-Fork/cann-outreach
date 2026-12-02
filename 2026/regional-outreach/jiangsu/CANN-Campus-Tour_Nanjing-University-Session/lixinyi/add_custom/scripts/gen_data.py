#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — 生成 add_custom 算子的输入测试数据

在昇腾环境（或任意装有 numpy 的机器）上执行：
    python3 gen_data.py [N2] [N1]

生成文件（写入当前目录）：
    input_x_{N2}_{N1}.bin   输入 x，float16，二进制
    input_y_{N2}_{N1}.bin   输入 y，float16，二进制
    golden_{N2}_{N1}.bin    期望输出 golden = x + y，float16，二进制
"""
import sys

import numpy as np


def gen_data(n2: int, n1: int) -> None:
    x = np.random.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    golden = (x + y).astype(np.float16)

    prefix = f"{n2}_{n1}"
    x.tofile(f"input_x_{prefix}.bin")
    y.tofile(f"input_y_{prefix}.bin")
    golden.tofile(f"golden_{prefix}.bin")
    print(f"[OK] 已生成 input_x_{prefix}.bin / input_y_{prefix}.bin / golden_{prefix}.bin")


if __name__ == "__main__":
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    gen_data(n2, n1)

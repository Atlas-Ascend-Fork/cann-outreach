#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate input data files (x.bin, y.bin) and golden output (golden.bin) for add_custom verification."""
import numpy as np
import os

SHAPE = (8, 128)  # [N2, N1]

def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    x = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    y = np.random.uniform(-10, 10, SHAPE).astype(np.float16)
    z = x + y  # golden, float16 arithmetic

    x.tofile(os.path.join(out_dir, "x.bin"))
    y.tofile(os.path.join(out_dir, "y.bin"))
    z.tofile(os.path.join(out_dir, "golden.bin"))
    print("Generated x.bin, y.bin, golden.bin with shape", SHAPE, "in", out_dir)

if __name__ == "__main__":
    main()

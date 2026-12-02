#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比 add_custom 输出 z.bin 与参考结果 golden.npy，验证算子正确性。"""
import sys
import numpy as np


def main():
    z_path = sys.argv[1] if len(sys.argv) > 1 else 'z.bin'
    golden_path = sys.argv[2] if len(sys.argv) > 2 else 'golden.npy'
    n2 = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n1 = int(sys.argv[4]) if len(sys.argv) > 4 else 2048

    z = np.fromfile(z_path, dtype=np.float16).reshape(n2, n1)
    golden = np.load(golden_path)

    if np.allclose(z.astype(np.float32), golden.astype(np.float32), rtol=1e-3, atol=1e-3):
        print('verify PASS: z == x + y')
        return 0
    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    print(f'verify FAILED: max diff = {diff.max():.6f}')
    return 1


if __name__ == '__main__':
    sys.exit(main())

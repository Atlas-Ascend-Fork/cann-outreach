#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证 atanh 算子输出结果：
  - 读取 ./data/input_x.bin 与 ./data/output_y.bin
  - 与 numpy 参考实现比较精度
用法:
  python3 verify_result.py [N4 N3 N2 N1]
默认 Shape 为 [4, 8, 16, 16]。
"""
import os
import sys
import numpy as np

SHAPE_DEFAULT = [4, 8, 16, 16]
ATOL = 1e-2  # float16 精度容差


def main():
    if len(sys.argv) == 5:
        shape = [int(v) for v in sys.argv[1:5]]
    else:
        shape = SHAPE_DEFAULT

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    x_path = os.path.join(data_dir, "input_x.bin")
    y_path = os.path.join(data_dir, "output_y.bin")
    if not os.path.exists(x_path):
        print("未找到输入文件 %s，请先运行 gen_data.py" % x_path)
        return 1
    if not os.path.exists(y_path):
        print("未找到算子输出文件 %s，请先执行算子推理生成输出" % y_path)
        return 1

    x = np.fromfile(x_path, dtype=np.float16).reshape(shape)
    y = np.fromfile(y_path, dtype=np.float16).reshape(shape)

    expect = np.arctanh(x.astype(np.float32))

    max_diff = np.max(np.abs(y.astype(np.float32) - expect))
    if np.allclose(y.astype(np.float32), expect, atol=ATOL, rtol=ATOL):
        print("校验通过: max_diff = %.6f" % max_diff)
        return 0
    print("校验失败: max_diff = %.6f" % max_diff)
    return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 add_custom 算子的测试输入数据 x.bin / y.bin（float16，shape [16, 32]）"""
import numpy as np
import os

length = 16 * 32

def write_file(name, data):
    data.tofile(name)
    print("生成文件: %s" % name)
    print("数据内容:\n", data)

if __name__ == "__main__":
    x = np.random.uniform(-10, 10, [length]).astype(np.float16)
    y = np.random.uniform(-10, 10, [length]).astype(np.float16)
    write_file("x.bin", x)
    write_file("y.bin", y)
    # 期望结果，供验证使用
    golden = np.add(x, y)
    write_file("golden.bin", golden)
    print("数据生成完成")

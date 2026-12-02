#!/usr/bin/env python3
"""生成 add_custom 算子验证数据。

add_custom 实现 z = x + y，x/y/z 均为二维 float16、ND 格式。
本脚本生成随机的 x、y 输入以及作为 gold 参考的 z，并以二进制文件保存，
供算子验证脚本读取比对。
"""
import numpy as np

SHAPE = (8, 2048)  # 二维 [N2, N1]


def main():
    x = np.random.uniform(-2.0, 2.0, SHAPE).astype(np.float16)
    y = np.random.uniform(-2.0, 2.0, SHAPE).astype(np.float16)
    z = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x.tofile("input_x.bin")
    y.tofile("input_y.bin")
    z.tofile("golden_z.bin")
    print(f"已生成 input_x.bin / input_y.bin / golden_z.bin, shape={SHAPE}, dtype=float16")


if __name__ == "__main__":
    main()

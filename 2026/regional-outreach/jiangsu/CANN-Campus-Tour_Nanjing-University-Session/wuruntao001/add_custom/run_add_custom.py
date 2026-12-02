#!/usr/bin/env python3
"""
add_custom 算子验证脚本
依赖：Python + numpy，配合 host 侧可执行程序 add_custom 或 CANN 环境运行
"""
import numpy as np

def verify():
    x = np.fromfile("input/x.bin", dtype=np.float16)
    y = np.fromfile("input/y.bin", dtype=np.float16)
    golden = np.fromfile("output/golden.bin", dtype=np.float16)
    try:
        z = np.fromfile("output/z.bin", dtype=np.float16)
    except FileNotFoundError:
        print("output/z.bin 不存在，请先运行编译后的 add_custom 可执行文件生成结果")
        return
    if np.array_equal(golden, z):
        print("verify pass")
    else:
        diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
        print(f"verify fail, max diff = {diff.max():.6f}")

if __name__ == "__main__":
    verify()

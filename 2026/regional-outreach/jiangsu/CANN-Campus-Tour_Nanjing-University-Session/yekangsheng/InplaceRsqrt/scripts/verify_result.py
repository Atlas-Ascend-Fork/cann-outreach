#!/usr/bin/env python3
# 校验算子输出：对比 device 原位覆盖后的结果与 numpy golden
# 用法: python3 verify_result.py [输出目录]   (默认 ./data)
#   运行算子前请备份输入:  cp data/input_self.bin data/input_backup.bin
#   运行算子后输出与输入为同一文件，脚本读取该文件进行对比
import numpy as np
import os
import sys


def main():
    data_dir = sys.argv[1] if len(sys.argv) >= 2 else "./data"

    x_backup = np.fromfile(os.path.join(data_dir, "input_backup.bin"), dtype=np.float16)
    y_device = np.fromfile(os.path.join(data_dir, "input_self.bin"), dtype=np.float16)

    if x_backup.size != y_device.size:
        print(f"[ERROR] size mismatch: backup={x_backup.size}, output={y_device.size}")
        sys.exit(1)

    # golden: 1/sqrt(x)，float32 计算后回落到 float16
    golden = (1.0 / np.sqrt(x_backup.astype(np.float32))).astype(np.float16)

    rtol, atol = 1e-3, 1e-3
    if np.allclose(y_device, golden, rtol=rtol, atol=atol):
        print("[PASS] InplaceRsqrt 结果校验通过")
    else:
        diff = np.abs(y_device.astype(np.float32) - golden.astype(np.float32))
        idx = int(np.argmax(diff))
        print(f"[FAIL] 最大偏差位于第 {idx} 个元素: device={y_device[idx]}, golden={golden[idx]}")
        sys.exit(1)


if __name__ == "__main__":
    main()

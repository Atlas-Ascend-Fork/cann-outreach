#!/usr/bin/env python3
# verify_result.py - 校验 add_custom 算子的输出结果
#
# 用法：python3 verify_result.py [result_z.bin]
#   result_z.bin 默认为 test/data/output_z.bin（设备上运行后回传的结果）
#
# 对比 output_z.bin 与 golden_z.bin，误差容差 1e-2（float16 精度）。

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "test", "data")

OUTPUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA_DIR, "output_z.bin")
GOLDEN = os.path.join(DATA_DIR, "golden_z.bin")

def main():
    if not os.path.exists(OUTPUT):
        print(f"[ERROR] 未找到输出文件: {OUTPUT}")
        print("请先运行算子并回传结果，或执行 script/gen_data.py 生成测试数据。")
        return 1
    if not os.path.exists(GOLDEN):
        print(f"[ERROR] 未找到参考数据: {GOLDEN}，请先执行 script/gen_data.py")
        return 1

    out = np.fromfile(OUTPUT, dtype=np.float16)
    golden = np.fromfile(GOLDEN, dtype=np.float16)

    if out.size != golden.size:
        print(f"[ERROR] 元素数不一致: output={out.size}, golden={golden.size}")
        return 1

    diff = np.abs(out.astype(np.float32) - golden.astype(np.float32))
    err = int(np.sum(diff > 1e-2))
    total = golden.size
    print(f"{total - err} / {total} passed")
    if err == 0:
        print("test pass")
        return 0
    idx = np.argmax(diff)
    print(f"test failed: 最大误差 {diff[idx]:.4f} @ index {idx}")
    return 1

if __name__ == "__main__":
    sys.exit(main())

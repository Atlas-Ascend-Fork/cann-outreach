#!/usr/bin/env python3
# 测试数据生成脚本：生成 atanh 算子的输入数据与精度比对基准
# 用法: python3 gen_data.py [元素总数，默认 1024]
import numpy as np
import os
import sys

def main():
    total_len = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # 输入 x：(-0.9, 0.9) 区间内的 float16 数据，避免 |x| 过大导致数值发散
    x = np.random.uniform(-0.9, 0.9, total_len).astype(np.float16)
    # 精度基准：z = atanh(x)，float16 计算
    golden = np.arctanh(x.astype(np.float32)).astype(np.float16)

    x.astype(np.float16).tofile(os.path.join(out_dir, "input_x.bin"))
    golden.tofile(os.path.join(out_dir, "golden_z.bin"))
    print(f"[gen_data] 生成 {total_len} 个 float16 元素:")
    print(f"[gen_data] 输入文件 : {os.path.join(out_dir, 'input_x.bin')}")
    print(f"[gen_data] 基准文件: {os.path.join(out_dir, 'golden_z.bin')}")

if __name__ == "__main__":
    main()

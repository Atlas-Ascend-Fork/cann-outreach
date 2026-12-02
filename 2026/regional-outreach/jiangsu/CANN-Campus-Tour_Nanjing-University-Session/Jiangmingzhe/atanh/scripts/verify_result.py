#!/usr/bin/env python3
# 精度比对脚本：比对算子输出 result_z.bin 与基准 golden_z.bin
# 用法: python3 verify_result.py [容差，默认 1e-3]
import numpy as np
import os
import sys

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    golden_path = os.path.join(script_dir, "golden_z.bin")
    result_path = os.path.join(script_dir, "result_z.bin")

    for p in (golden_path, result_path):
        if not os.path.exists(p):
            print(f"[verify] 缺少文件: {p}")
            sys.exit(1)

    golden = np.fromfile(golden_path, dtype=np.float16)
    result = np.fromfile(result_path, dtype=np.float16)

    if golden.shape != result.shape:
        print(f"[verify] 形状不一致: golden {golden.shape} vs result {result.shape}")
        sys.exit(1)

    rtol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
    diff = np.abs(golden.astype(np.float32) - result.astype(np.float32))
    ok = np.allclose(result.astype(np.float32), golden.astype(np.float32), rtol=rtol, atol=1e-3)

    print(f"[verify] 元素总数 : {golden.size}")
    print(f"[verify] 最大误差 : {diff.max():.6f}")
    print(f"[verify] 平均误差 : {diff.mean():.6f}")
    print("[verify] 比对结果 : PASS" if ok else "[verify] 比对结果 : FAIL")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()

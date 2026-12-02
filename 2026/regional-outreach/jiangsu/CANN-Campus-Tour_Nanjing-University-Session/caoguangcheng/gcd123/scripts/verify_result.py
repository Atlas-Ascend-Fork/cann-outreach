#!/usr/bin/env python3
# ======================================================================
# gcd123 结果比对脚本
#
# 比对算子实际输出 out.bin 与期望输出 expect_out.bin（由 gen_data.py 生成）：
#   python3 verify_result.py [out.bin]
#   out.bin 默认为当前目录下的算子输出文件
# ======================================================================
import os
import sys
import numpy as np

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = sys.argv[1] if len(sys.argv) > 1 else "out.bin"
    expect_path = os.path.join(script_dir, "expect_out.bin")

    for p in (out_path, expect_path):
        if not os.path.exists(p):
            print("[verify] ERROR: file not found: %s" % p)
            sys.exit(1)

    out = np.fromfile(out_path, dtype=np.float16)
    expect = np.fromfile(expect_path, dtype=np.float16)

    if out.size != expect.size:
        print("[verify] FAIL: size mismatch, out=%d, expect=%d" % (out.size, expect.size))
        sys.exit(1)

    # 两侧均为非负整数，容差按整数逐元素精确比较（容许 float16 舍入差异）
    out_i = np.rint(out.astype(np.float64)).astype(np.int64)
    exp_i = np.rint(expect.astype(np.float64)).astype(np.int64)
    mismatch = np.nonzero(out_i != exp_i)[0]

    if mismatch.size == 0:
        print("[verify] PASS: all %d elements match." % out.size)
    else:
        print("[verify] FAIL: %d mismatched elements, first 10:" % mismatch.size)
        for idx in mismatch[:10]:
            print("  idx=%d out=%d expect=%d" % (idx, out_i[idx], exp_i[idx]))
        sys.exit(1)

if __name__ == "__main__":
    main()

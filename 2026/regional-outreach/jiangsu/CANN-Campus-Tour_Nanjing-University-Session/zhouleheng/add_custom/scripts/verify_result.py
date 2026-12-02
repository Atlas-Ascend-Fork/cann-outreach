#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子的输出结果与基准结果是否一致。

以 gen_data.py 生成的 z_golden.bin 为基准，逐元素比较算子输出 z.bin。
float16 单次加法的误差量级约为 1 ulp，因此默认容差为
    atol = 2e-2、rtol = 1e-3（可在命令行调整）。

退出码: 0 表示校验通过，1 表示不一致，2 表示输入非法。

示例:
    python3 scripts/verify_result.py --out artifacts/z.bin --golden artifacts/z_golden.bin
    python3 scripts/verify_result.py --out z.bin --golden z_golden.bin --atol 1e-2 --rtol 1e-3
"""

import argparse
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="校验 add_custom 算子输出")
    parser.add_argument("--out", required=True, help="算子实际输出 z.bin")
    parser.add_argument("--golden", required=True, help="基准结果 z_golden.bin")
    parser.add_argument("--atol", type=float, default=2e-2, help="绝对容差")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对容差")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.out):
        sys.exit("ERROR: 找不到算子输出文件 {}".format(args.out))
    if not os.path.isfile(args.golden):
        sys.exit("ERROR: 找不到基准文件 {}".format(args.golden))

    try:
        import numpy as np
    except ImportError:
        sys.exit("ERROR: 需要 numpy，请先执行 pip3 install numpy")

    out = np.fromfile(args.out, dtype=np.float16)
    golden = np.fromfile(args.golden, dtype=np.float16)
    if out.size != golden.size:
        sys.exit("ERROR: 数据量不一致，算子输出 {} 个元素，基准 {} 个元素".format(out.size, golden.size))

    out_f = out.astype(np.float32)
    golden_f = golden.astype(np.float32)

    # 逐元素是否落在容差范围内
    diff = np.abs(out_f - golden_f)
    tolerance = args.atol + args.rtol * np.abs(golden_f)
    mismatch = diff > tolerance

    max_diff = float(diff.max()) if diff.size else 0.0
    mismatch_cnt = int(mismatch.sum())

    print("[verify] 元素个数        = {}".format(out.size))
    print("[verify] 最大绝对误差    = {:.6e}".format(max_diff))
    print("[verify] 容差(atol/rtol) = {:.2e} / {:.2e}".format(args.atol, args.rtol))
    print("[verify] 超差元素个数    = {}".format(mismatch_cnt))

    if mismatch_cnt != 0:
        index = int(np.argmax(mismatch))
        print("[verify] 首个超差位置    = index {}: out={} golden={}".format(
            index, out[index], golden[index]))
        print("[verify] 结果: FAIL")
        return 1

    print("[verify] 结果: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

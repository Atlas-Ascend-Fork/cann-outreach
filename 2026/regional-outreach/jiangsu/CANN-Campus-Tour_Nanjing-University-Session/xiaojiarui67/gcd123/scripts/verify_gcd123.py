#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gcd123 算子验证脚本。

功能：
1. 生成 4 维 Broadcast 测试用例（输入 self/other 与期望输出 out），
   保存为 .npy 文件，供设备侧验证时喂入算子；
2. 对算子执行后导出的 out 结果（.npy 文件）与本地参考实现逐元素比对。

用法：
    python3 verify_gcd123.py --case basic --outdir ./testdata
    python3 verify_gcd123.py --check ./testdata/expected_out.npy ./out_dump.npy

仅依赖 numpy；不依赖 torch_npu，可在任意环境运行。
"""

import argparse
import math
import os

import numpy as np

FP16_EPS = 1e-3  # float16 量级的最小判断阈值


def ref_gcd(a, b):
    """参考实现：float16 值向 0 截断取绝对值后做欧几里得 GCD。"""
    ia = abs(int(a))
    ib = abs(int(b))
    return float(math.gcd(ia, ib))


def build_case(shape_self, shape_other):
    """构造一对满足 Broadcast 关系的 4 维输入及期望输出。"""
    out_shape = [max(s, o) for s, o in zip(shape_self, shape_other)]
    for s, o in zip(shape_self, shape_other):
        if s != o and s != 1 and o != 1:
            raise ValueError("shapes do not satisfy broadcast: %s vs %s" % (shape_self, shape_other))

    rng = np.random.default_rng(2026)
    # 生成 [1, 200] 范围内的整数值 float16，便于 GCD 语义直观可校验
    self_np = rng.integers(1, 200, size=shape_self).astype(np.float16)
    other_np = rng.integers(1, 200, size=shape_other).astype(np.float16)

    expected = np.zeros(out_shape, dtype=np.float16)
    for idx in np.ndindex(*out_shape):
        sv = self_np[tuple(i if d != 1 else 0 for i, d in zip(idx, shape_self))]
        ov = other_np[tuple(i if d != 1 else 0 for i, d in zip(idx, shape_other))]
        expected[idx] = ref_gcd(sv, ov)
    return self_np, other_np, expected


def case_basic():
    # 同 shape：[2, 3, 4, 5]
    return build_case([2, 3, 4, 5], [2, 3, 4, 5])


def case_broadcast_n1():
    # other 在最内维 N1 上为 1：[2, 3, 4, 1] vs [2, 3, 4, 5]
    return build_case([2, 3, 4, 1], [2, 3, 4, 5])


def case_broadcast_n4():
    # self 在最外维 N4 上为 1：[1, 3, 4, 5] vs [2, 3, 4, 5]
    return build_case([1, 3, 4, 5], [2, 3, 4, 5])


CASES = {
    "basic": case_basic,
    "broadcast_n1": case_broadcast_n1,
    "broadcast_n4": case_broadcast_n4,
}


def save_case(outdir, name, self_np, other_np, expected):
    os.makedirs(outdir, exist_ok=True)
    paths = {
        "self": os.path.join(outdir, "%s_self.npy" % name),
        "other": os.path.join(outdir, "%s_other.npy" % name),
        "expected_out": os.path.join(outdir, "%s_expected_out.npy" % name),
    }
    np.save(paths["self"], self_np)
    np.save(paths["other"], other_np)
    np.save(paths["expected_out"], expected)
    print("[INFO] 用例 %s 已生成：" % name)
    for k, p in paths.items():
        print("       %s -> %s (shape=%s)" % (k, p, list(np.load(p).shape)))


def check(dumped_path, expected_path):
    dumped = np.load(dumped_path)
    expected = np.load(expected_path)
    if dumped.shape != expected.shape:
        print("[FAIL] shape 不一致: dumped=%s expected=%s" % (dumped.shape, expected.shape))
        return 1
    diff = np.abs(dumped.astype(np.float32) - expected.astype(np.float32))
    bad = diff > FP16_EPS
    if bad.any():
        print("[FAIL] %d 个元素不一致，示例坐标: %s" % (bad.sum(), list(zip(*np.nonzero(bad))[:1])))
        return 1
    print("[PASS] %s 与参考结果一致（%d 个元素）。" % (dumped_path, expected.size))
    return 0


def main():
    parser = argparse.ArgumentParser(description="Gcd123 算子验证脚本")
    parser.add_argument("--case", choices=sorted(CASES.keys()), default="basic",
                        help="要生成的测试用例名称")
    parser.add_argument("--outdir", default="./testdata", help="测试数据输出目录")
    parser.add_argument("--check", nargs=2, metavar=("DUMPED", "EXPECTED"),
                        help="比对算子实际输出与期望输出后退出")
    args = parser.parse_args()

    if args.check:
        raise SystemExit(check(args.check[0], args.check[1]))

    self_np, other_np, expected = CASES[args.case]()
    save_case(args.outdir, args.case, self_np, other_np, expected)
    print("[INFO] 请将 self/other 喂入设备侧算子，把导出的 out 保存为 .npy 后执行：")
    print("       python3 %s --check <out_dump.npy> %s/%s_expected_out.npy"
          % (os.path.abspath(__file__), args.outdir, args.case))


if __name__ == "__main__":
    main()

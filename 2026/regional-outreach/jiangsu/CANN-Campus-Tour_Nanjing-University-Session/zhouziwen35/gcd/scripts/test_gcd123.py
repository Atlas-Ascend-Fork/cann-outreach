#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子验证脚本（CPU 侧参考实现对照）

功能：
  1. 生成多组满足 Broadcast 关系的 4 维 float16 输入（self, other）；
  2. 用 numpy 参考实现计算期望输出（GCD）；
  3. 若环境中可用 acl（昇腾环境已装好并部署算子），则调用算子实算并比对；
     否则仅执行参考实现自检，用于本地验证脚本逻辑。

用法：
  python3 scripts/test_gcd123.py            # 仅参考自检
  python3 scripts/test_gcd123.py --acl      # 在昇腾环境调用算子比对
"""

import argparse
import math
import random

import numpy as np

SHAPES = [
    # (self_shape, other_shape) 均为 4 维 [N4, N3, N2, N1]
    ((4, 3, 2, 5), (4, 3, 2, 5)),   # 完全同形
    ((4, 3, 2, 5), (1, 1, 1, 1)),   # 标量广播
    ((1, 3, 1, 5), (4, 1, 2, 1)),   # 混合广播
    ((2, 2, 2, 2), (2, 1, 1, 2)),   # 部分维广播
]


def gcd_pair(a: int, b: int) -> int:
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def reference_gcd(self_arr: np.ndarray, other_arr: np.ndarray) -> np.ndarray:
    """numpy 参考实现：逐元素辗转相除"""
    si = self_arr.astype(np.int32)
    oi = other_arr.astype(np.int32)
    out = np.empty(np.broadcast_shapes(si.shape, oi.shape), dtype=np.int32)
    it = np.nditer([si, oi, None])
    for a, b, g in it:
        g[...] = gcd_pair(a, b)
    out[...] = it.operands[2]
    return out.astype(np.float16)


def gen_case(self_shape, other_shape):
    """生成正整数用例（float16 精度范围内，值 <= 2048）"""
    def gen(shape):
        arr = np.random.randint(1, 2048, size=shape).astype(np.float16)
        return arr
    return gen(self_shape), gen(other_shape)


def run_acl(self_arr, other_arr):
    """在昇腾环境下调用已部署的 gcd123 算子（需自行部署后启用）。"""
    import acl  # noqa: F401  pyACL
    raise NotImplementedError(
        "请按所使用的算子部署/调用框架（如 aclop 验证工程或 pyACL）"
        "实现 gcd123 的实算调用，并与 reference_gcd 结果比对。"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acl", action="store_true", help="调用昇腾算子实算比对")
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)

    cases = 0
    for self_shape, other_shape in SHAPES:
        self_arr, other_arr = gen_case(self_shape, other_shape)
        expect = reference_gcd(self_arr, other_arr)
        assert expect.shape == np.broadcast_shapes(self_shape, other_shape)
        # 抽查若干元素
        for _ in range(5):
            idx = tuple(np.random.randint(0, d) for d in expect.shape)
            a = self_arr[tuple(0 if self_shape[i] == 1 else idx[i] for i in range(4))]
            b = other_arr[tuple(0 if other_shape[i] == 1 else idx[i] for i in range(4))]
            assert int(expect[idx]) == gcd_pair(a, b)
        cases += 1
        print(f"[OK] case {cases}: {self_shape} vs {other_shape} -> {expect.shape}")

    if args.acl:
        print("正在调用昇腾算子实算比对 ...")
        for self_shape, other_shape in SHAPES:
            self_arr, other_arr = gen_case(self_shape, other_shape)
            expect = reference_gcd(self_arr, other_arr)
            actual = run_acl(self_arr, other_arr)
            np.testing.assert_allclose(actual, expect)
            print(f"[OK] acl case: {self_shape} vs {other_shape}")

    print(f"全部 {cases} 组参考用例通过。")


if __name__ == "__main__":
    main()

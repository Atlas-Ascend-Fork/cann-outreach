#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_gcd123.py — gcd123 算子验证脚本（参考实现 / golden 数据生成）

功能：
  1. 生成若干组随机 4 维 Broadcast 形状用例（float16 按整数值取数）；
  2. 用纯 Python 参考实现（欧几里得算法 + 广播索引）计算期望输出（golden）；
  3. --dump 导出输入用例与 golden 文本，供上板执行后逐元素比对；
  4. --actual 可将设备侧实际输出与 golden 比对并报告一致性。

用法：
  python3 verify_gcd123.py                        # 生成随机用例并自校验
  python3 verify_gcd123.py --cases 10             # 指定用例数
  python3 verify_gcd123.py --dump golden_dir      # 导出 golden 数据
  python3 verify_gcd123.py --actual actual.txt    # 与设备输出比对
"""

import argparse
import os
import random
import sys

MAX_VALUE = 1000  # 参与运算的整数值上限（float16 可精确表示）


def gcd_ref(a, b):
    """欧几里得算法参考实现"""
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def product(seq):
    r = 1
    for x in seq:
        r *= x
    return r


def gen_shapes(rng):
    """生成一对满足 4 维 Broadcast 关系的形状 [N4, N3, N2, N1] 及广播后输出形状"""
    out_shape = [rng.randint(1, 5) for _ in range(4)]
    self_shape = []
    other_shape = []
    for dim in out_shape:
        self_shape.append(1 if rng.random() < 0.4 else dim)
        other_shape.append(1 if rng.random() < 0.4 else dim)
    return self_shape, other_shape, out_shape


def broadcast_strides(shape, out_shape):
    """广播展开后的步幅：广播维为 0，否则为右侧输出维度连乘积"""
    stride = [0] * 4
    stride[3] = 0 if shape[3] == 1 else 1
    stride[2] = 0 if shape[2] == 1 else stride[3] * out_shape[3]
    stride[1] = 0 if shape[1] == 1 else stride[2] * out_shape[2]
    stride[0] = 0 if shape[0] == 1 else stride[1] * out_shape[1]
    return stride


def compute_expected(self_vals, self_shape, other_vals, other_shape, out_shape):
    """按广播索引逐元素计算期望 GCD，返回扁平结果列表"""
    self_stride = broadcast_strides(self_shape, out_shape)
    other_stride = broadcast_strides(other_shape, out_shape)
    out_total = product(out_shape)
    expected = []
    for flat in range(out_total):
        c1 = flat % out_shape[3]
        t3 = flat // out_shape[3]
        c2 = t3 % out_shape[2]
        t2 = t3 // out_shape[2]
        c3 = t2 % out_shape[1]
        c4 = t2 // out_shape[1]
        coords = (c4, c3, c2, c1)
        self_off = sum(c * s for c, s in zip(coords, self_stride))
        other_off = sum(c * s for c, s in zip(coords, other_stride))
        expected.append(gcd_ref(self_vals[self_off], other_vals[other_off]))
    return expected


def sanity_check(expected, self_vals, other_vals):
    """基本合法性校验：GCD 非负且不超过两个输入的最大值"""
    return all(0 <= g <= max(a, b)
               for g, a, b in zip(expected, self_vals, other_vals))


def main():
    parser = argparse.ArgumentParser(description="gcd123 golden 校验工具")
    parser.add_argument("--cases", type=int, default=5, help="随机用例数量")
    parser.add_argument("--seed", type=int, default=123, help="随机种子")
    parser.add_argument("--dump", type=str, default="", help="导出用例与 golden 的目录")
    parser.add_argument("--actual", type=str, default="", help="设备侧实际输出文件（与 golden 比对）")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_ok = True

    for case_id in range(args.cases):
        self_shape, other_shape, out_shape = gen_shapes(rng)
        self_total = product(self_shape)
        other_total = product(other_shape)

        self_vals = [float(rng.randint(0, MAX_VALUE)) for _ in range(self_total)]
        other_vals = [float(rng.randint(0, MAX_VALUE)) for _ in range(other_total)]

        expected = compute_expected(self_vals, self_shape, other_vals, other_shape, out_shape)
        ok = sanity_check(expected, self_vals, other_vals)
        all_ok = all_ok and ok
        print(f"case {case_id}: self={self_shape} other={other_shape} -> out={out_shape} "
              f"total={product(out_shape)} [{'OK' if ok else 'FAIL'}]")

        if args.dump:
            os.makedirs(args.dump, exist_ok=True)
            with open(os.path.join(args.dump, f"case{case_id}_golden.txt"), "w") as f:
                f.write(f"self_shape: {self_shape}\n")
                f.write(f"other_shape: {other_shape}\n")
                f.write(f"out_shape: {out_shape}\n")
                f.write("self_data: " + " ".join(str(int(v)) for v in self_vals) + "\n")
                f.write("other_data: " + " ".join(str(int(v)) for v in other_vals) + "\n")
                f.write("expected: " + " ".join(str(v) for v in expected) + "\n")

        if args.actual and case_id == 0:
            # 读取设备侧输出（空白分隔的整数序列），与 golden 逐元素比对
            with open(args.actual) as f:
                actual = [int(x) for x in f.read().split()]
            if actual == expected:
                print(f"case {case_id}: 实际输出与 golden 一致 ({len(actual)} 个元素)")
            else:
                print(f"case {case_id}: 实际输出与 golden 不一致！")
                for i, (a, e) in enumerate(zip(actual, expected)):
                    if a != e:
                        print(f"  first diff @ {i}: actual={a}, expected={e}")
                        break
                all_ok = False

    if args.dump:
        print(f"golden 数据已导出到 {os.path.abspath(args.dump)}")
    print("ALL OK" if all_ok else "SOME CASES FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

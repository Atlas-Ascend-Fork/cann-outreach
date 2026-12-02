#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子单元测试（6 种 broadcast 场景）

测试内容：
1. 用 numpy 复现 op_host/gcd_custom.cpp 中的广播 stride 计算与输出 shape 推导，
   并与 numpy 原生广播语义交叉验证，确认 TilingData 数学正确性；
2. 对 6 种 broadcast 场景生成输入 self / other 与期望输出 golden 的 .bin 数据文件，
   供算子部署后在 NPU 侧做端到端精度比对。

运行：python3 scripts/test_gcd.py
依赖：numpy
"""
import os
import sys

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# ----------------------------------------------------------------------
# 与 op_host/gcd_custom.cpp 中 CalBroadcast / InferShape 相同的算法（Python 版）
# ----------------------------------------------------------------------
def broadcast_out_shape(shape_a, shape_b):
    """4 维右对齐广播：out[i] = max(a[i], b[i])，缺失高维补 1"""
    assert len(shape_a) <= 4 and len(shape_b) <= 4, "本算子按 4 维设计"
    if len(shape_a) != len(shape_b) and 1 not in (len(shape_a), len(shape_b)):
        pass  # 维度数不同属正常广播场景
    md = max(len(shape_a), len(shape_b))
    a = [1] * (md - len(shape_a)) + list(shape_a)
    b = [1] * (md - len(shape_b)) + list(shape_b)
    out = []
    for x, y in zip(a, b):
        assert x == y or x == 1 or y == 1, "shape 不满足 broadcast 关系"
        out.append(max(x, y))
    return tuple(out)


def broadcast_strides(shape):
    """4 维广播语义下的元素步长：某维为 1 时步长记 0（右对齐补 1）"""
    dims = [1] * (4 - len(shape)) + list(shape)
    strides = [0] * 4
    inner = 1
    for i in range(3, -1, -1):
        strides[i] = 0 if dims[i] == 1 else inner
        inner *= dims[i]
    return dims, strides


def gather_by_strides(flat, dims, strides, out_shape4):
    """按步长语义把（可能广播的）flat 张量展开为 out_shape4 形状——复现 Kernel 侧取数"""
    idx = np.indices(out_shape4)
    flat_idx = np.zeros(out_shape4, dtype=np.int64)
    for i in range(4):
        flat_idx += idx[i] * strides[i]
    return flat[flat_idx]


# ----------------------------------------------------------------------
# 6 种 broadcast 场景
# ----------------------------------------------------------------------
def make_values(shape, base):
    """构造可被 float16 精确表示的小整数测试值"""
    n = int(np.prod(shape)) if shape else 1
    vals = [(base + i * 3) % 48 + 1 for i in range(n)]
    return np.array(vals, dtype=np.float16)


SCENARIOS = [
    # (名称, self shape, other shape, 值偏移)
    ("1_same_shape",     [2, 2, 2, 2], [2, 2, 2, 2],  0),  # 同 shape
    ("2_scalar",         [2, 2, 2, 2], [1, 1, 1, 1], 10),  # 标量广播
    ("3_tail_dims",      [2, 2, 2, 2], [1, 1, 2, 2], 20),  # 高维广播
    ("4_2d_input",       [2, 2, 2, 2], [2, 2],        30),  # 2 维输入右对齐
    ("5_mixed_broadcast",[1, 2, 1, 2], [2, 1, 2, 1], 40),  # 双向广播 out=[2,2,2,2]
    ("6_leading_ones",   [2, 2, 2, 2], [2, 1, 1, 1], 50),  # 前维广播
]


def run_case(name, self_shape, other_shape, base):
    out_shape = broadcast_out_shape(self_shape, other_shape)

    # 输入数据（含边界值：0 与较大互质数）
    self_flat = make_values(tuple(self_shape), base)
    other_flat = make_values(tuple(other_shape), base)
    self_flat[0] = 0.0          # 边界：gcd(0, x) = x
    other_flat[0] = 6.0
    self_flat[-1] = 49.0        # 边界：互质
    other_flat[-1] = 9.0

    # 复现 Host 侧 Tiling 计算
    out_shape4 = (1, 1, 1, 1)
    out_shape4 = tuple([1] * (4 - len(out_shape)) + list(out_shape))
    _, self_strides = broadcast_strides(tuple(self_shape))
    _, other_strides = broadcast_strides(tuple(other_shape))

    # 交叉验证 1：stride 取数结果必须与 numpy 原生广播一致
    self_gathered = gather_by_strides(self_flat, broadcast_strides(tuple(self_shape))[0],
                                      self_strides, out_shape4)
    other_gathered = gather_by_strides(other_flat, broadcast_strides(tuple(other_shape))[0],
                                       other_strides, out_shape4)
    np_self = np.broadcast_to(self_flat.reshape(self_shape) if self_shape else self_flat, out_shape4)
    np_other = np.broadcast_to(other_flat.reshape(other_shape) if other_shape else other_flat, out_shape4)
    assert np.array_equal(self_gathered, np_self), f"[{name}] self stride 计算与 numpy 广播不一致"
    assert np.array_equal(other_gathered, np_other), f"[{name}] other stride 计算与 numpy 广播不一致"

    # golden：逐元素 GCD（float16 整数值，转 int64 求精确最大公约数）
    golden = np.gcd(self_gathered.astype(np.int64), other_gathered.astype(np.int64)).astype(np.float16)

    # 保存 .bin 数据（部署后 NPU 端到端比对用）
    case_dir = os.path.join(OUT_DIR, name)
    os.makedirs(case_dir, exist_ok=True)
    self_flat.astype(np.float16).tofile(os.path.join(case_dir, "input_self.bin"))
    other_flat.astype(np.float16).tofile(os.path.join(case_dir, "input_other.bin"))
    golden.astype(np.float16).tofile(os.path.join(case_dir, "golden_out.bin"))
    with open(os.path.join(case_dir, "shape.txt"), "w", encoding="utf-8") as f:
        f.write(f"self={self_shape} other={other_shape} out={out_shape}\n")

    print(f"[PASS] {name}: self={self_shape} other={other_shape} -> out={out_shape}, "
          f"golden 示例 {golden.flatten()[:4].tolist()}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, self_shape, other_shape, base in SCENARIOS:
        run_case(name, self_shape, other_shape, base)
    print(f"\n全部 {len(SCENARIOS)} 种 broadcast 场景测试通过，数据文件已生成：{OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

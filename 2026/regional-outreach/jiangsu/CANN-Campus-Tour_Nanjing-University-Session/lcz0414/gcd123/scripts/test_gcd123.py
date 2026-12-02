#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端测试（torch + torch_npu）—— Gcd123 算子

前置条件：
  1. 已安装 CANN 并 source 对应 setenv.bash；
  2. 已安装本算子包 build_out/custom_opp_*.run；
  3. torch / torch_npu 版本与 CANN 版本配套。

测试用例（float16、4D、整数值）：
  T1 同 shape        [4, 3, 2, 2]  vs [4, 3, 2, 2]
  T2 标量广播        [4, 3, 2, 2]  vs [1, 1, 1, 1]
  T3 逐维广播        [4, 1, 2, 1]  vs [1, 3, 1, 2]
  T4 尾部广播        [2, 3, 8, 16] vs [1, 1, 8, 16]
  T5 零值与负值      [2, 3, 4, 4]  vs [2, 3, 4, 4]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import gcd_broadcast  # numpy 参考实现

DEVICE = "npu:0"
DTYPE = torch.float16


def get_op():
    """从 torch_npu 获取已安装的算子接口（名称以 OpDef 注册名为准）"""
    for name in ("Gcd123", "gcd123"):
        op = getattr(torch.ops.npu, name, None)
        if op is not None:
            return op
    raise RuntimeError("未找到 torch.ops.npu.Gcd123：请确认算子包已安装且 torch_npu 已加载")


def make_int_tensor(shape, seed, value_range=(1, 1024)):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(value_range[0], value_range[1] + 1, list(shape), generator=g)
    return t.to(DTYPE)


def make_special_tensor(shape, seed):
    """含 0 与负值的整数值张量"""
    t = make_int_tensor(shape, seed)
    flat = t.flatten()
    flat[torch.arange(0, flat.numel(), 7)] = 0
    idx = torch.arange(3, flat.numel(), 11)
    flat[idx] = -flat[idx].abs()
    return t


def run_case(op, name, self_shape, other_shape, special=False):
    self_t = (make_special_tensor(self_shape, 100) if special
              else make_int_tensor(self_shape, 100)).to(DEVICE)
    other_t = (make_special_tensor(other_shape, 101) if special
               else make_int_tensor(other_shape, 101)).to(DEVICE)
    out_t = op(self_t, other_t)
    out = out_t.cpu().numpy()
    expected = gcd_broadcast(self_t.cpu().numpy(), other_t.cpu().numpy())
    ok = (out.shape == expected.shape
          and np.array_equal(out.astype(np.float64), expected.astype(np.float64)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: self={self_shape} other={other_shape} out={out.shape}")
    if not ok:
        diff = np.abs(out.astype(np.float64) - expected.astype(np.float64))
        bad = np.nonzero(diff)[0]
        if bad.size:
            i = int(bad.flat[0])
            print(f"    首个不一致 idx={i}: actual={out.flat[i]}, expected={expected.flat[i]}")
    return ok


def main():
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        print("[SKIP] 未安装 torch_npu，无法执行端到端测试")
        return 2
    if not torch.npu.is_available():
        print("[SKIP] NPU 设备不可用，无法执行端到端测试")
        return 2

    op = get_op()
    cases = [
        ("T1 同 shape", (4, 3, 2, 2), (4, 3, 2, 2), False),
        ("T2 标量广播", (4, 3, 2, 2), (1, 1, 1, 1), False),
        ("T3 逐维广播", (4, 1, 2, 1), (1, 3, 1, 2), False),
        ("T4 尾部广播", (2, 3, 8, 16), (1, 1, 8, 16), False),
        ("T5 零值与负值", (2, 3, 4, 4), (2, 3, 4, 4), True),
    ]
    results = [run_case(op, name, s, o, sp) for (name, s, o, sp) in cases]
    print(f"\n总计: {sum(results)}/{len(results)} 通过")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

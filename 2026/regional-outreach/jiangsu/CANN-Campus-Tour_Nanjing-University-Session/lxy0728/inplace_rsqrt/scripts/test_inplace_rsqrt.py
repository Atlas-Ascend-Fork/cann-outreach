#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""InplaceRsqrt 算子验证脚本。

用法：
  python scripts/test_inplace_rsqrt.py --reference    # CPU 参考值对比（纯 numpy，无需 NPU）
  python scripts/test_inplace_rsqrt.py                # NPU 实测：调用算子后与参考值对比
                                                        （需 torch + torch_npu，且算子已安装到环境）
  python scripts/test_inplace_rsqrt.py --shape 4 3 2 5
"""

import argparse
import math
import sys

import numpy as np


# ---------------------------------------------------------------------------
# 参考实现：1/sqrt(x)，float16 精度
# ---------------------------------------------------------------------------
def rsqrt_ref(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float16)
    out = np.empty_like(x, dtype=np.float16)
    x64 = x.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 1.0 / np.sqrt(np.where(x64 == 0, np.nan, x64))
    r = np.where(x64 == 0, np.inf, r)
    r = np.where(np.isnan(x64), np.nan, r)
    out[...] = r.astype(np.float16)
    return out


def make_cases():
    """构造 4D [N4, N3, N2, N1] 测试用例，覆盖常规值、0、负数、NaN。"""
    rng = np.random.default_rng(2026)
    shape = (4, 3, 2, 5)
    x = rng.uniform(0.1, 100.0, size=shape).astype(np.float16)
    cases = {"normal(4,3,2,5)": x}

    # 边界值用例：0（-> inf）、负数（-> nan）、NaN 保持 NaN
    edge = x.copy()
    edge[0, 0, 0, 0] = 0.0
    edge[0, 0, 0, 1] = -4.0
    edge[0, 0, 0, 2] = np.nan
    edge[0, 0, 0, 3] = 1.0  # rsqrt(1) == 1
    edge[0, 0, 0, 4] = 4.0  # rsqrt(4) == 0.5
    cases["edge(4,3,2,5)"] = edge
    return cases


def check(name: str, got: np.ndarray, x: np.ndarray) -> bool:
    expect = rsqrt_ref(x)
    got = np.asarray(got, dtype=np.float16)

    both_nan = np.isnan(expect) & np.isnan(got)
    diff = np.where(both_nan, 0.0, np.abs(got.astype(np.float64) - expect.astype(np.float64)))
    denom = np.maximum(np.abs(expect.astype(np.float64)), 1e-7)
    max_rel = float(np.max(diff / denom)) if diff.size else 0.0

    # inf 位置必须一致
    inf_match = np.array_equal(np.isinf(expect), np.isinf(got))
    passed = max_rel < 1e-2 and inf_match
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}: max_rel_err={max_rel:.3e}, inf_match={inf_match}")
    return passed


def run_reference() -> int:
    """CPU 参考模式：仅验证参考实现与边界语义，不依赖 NPU。"""
    print("== 参考模式（CPU / numpy）==")
    ok = True
    for name, x in make_cases().items():
        got = rsqrt_ref(x)
        # 参考模式校验语义：rsqrt(1)==1, rsqrt(4)==0.5, rsqrt(0)==inf, 负数->nan
        if name.startswith("edge"):
            sem = (
                got[0, 0, 0, 3] == 1.0
                and got[0, 0, 0, 4] == np.float16(0.5)
                and np.isinf(got[0, 0, 0, 0])
                and np.isnan(got[0, 0, 0, 1])
            )
            print(f"  [{'PASS' if sem else 'FAIL'}] {name}: 语义校验 rsqrt(1)=1, rsqrt(4)=0.5, rsqrt(0)=inf, (-)->nan")
            ok = ok and sem
    print("参考模式完成。")
    return 0 if ok else 1


def run_npu(shape) -> int:
    """NPU 实测模式：调用已安装的 InplaceRsqrt 算子并对比参考值。"""
    try:
        import torch
        import torch_npu  # noqa: F401  初始化 NPU
    except ImportError:
        print("未安装 torch / torch_npu，无法进行 NPU 实测；请先运行 --reference 模式。")
        return 1

    rng = np.random.default_rng(2026)
    x_np = rng.uniform(0.1, 100.0, size=shape).astype(np.float16)
    x = torch.from_numpy(x_np).npu()

    # 依适配器版本不同，调用入口可能是以下之一；逐个尝试
    callers = []
    if hasattr(torch_npu, "npu") and hasattr(torch_npu.npu, "inplace_rsqrt"):
        callers.append(("torch_npu.npu.inplace_rsqrt", torch_npu.npu.inplace_rsqrt))
    try:
        import torch.ops as tops
        if hasattr(tops.npu, "inplace_rsqrt"):
            callers.append(("torch.ops.npu.inplace_rsqrt", tops.npu.inplace_rsqrt))
    except Exception:
        pass

    if not callers:
        print("未找到已注册的 inplace_rsqrt 算子入口；请确认 .opkg 已安装且适配器已加载。")
        return 1

    ok = True
    for name, fn in callers:
        y = x.clone()
        fn(y)  # 原位调用
        got = y.cpu().numpy()
        ok = check(name, got, x_np) and ok
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="InplaceRsqrt 算子验证")
    parser.add_argument("--reference", action="store_true", help="仅运行 CPU 参考实现校验")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 3, 2, 5],
                        metavar=("N4", "N3", "N2", "N1"), help="NPU 模式下的 4 维 Shape")
    args = parser.parse_args()

    if args.reference:
        return run_reference()
    return run_npu(tuple(args.shape))


if __name__ == "__main__":
    sys.exit(main())

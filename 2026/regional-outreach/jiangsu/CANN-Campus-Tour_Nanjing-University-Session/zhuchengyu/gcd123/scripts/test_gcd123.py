#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子功能验证脚本
========================

功能：
  1. 提供与算子语义一致的 NumPy 参考实现（向零截断 + 绝对值 + 欧几里得 GCD）；
  2. 构造多组输入（相同 Shape、逐维广播、含 0 / 负数）；
  3. 调用 gcd123 算子得到 out；
  4. 用 torch.allclose 与参考结果对比，全部通过即验证成功。

用法：
  python3 scripts/test_gcd123.py            # 需要 NPU 与已构建 / 注册的算子
  python3 scripts/test_gcd123.py --ref-only # 仅自检参考实现（无需 NPU）

说明：
  算子的调用绑定取决于其注册进 CANN 运行时的方式。本脚本默认使用
  torch + torch_npu 路径，并在 call_gcd123() 中集中封装；如实际注册方式
  不同（例如经 ACL / GE 图调用），只需替换 call_gcd123() 的实现即可，
  参考实现与对比逻辑无需改动。
"""

import argparse
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# 参考实现（与算子语义一致）
# ---------------------------------------------------------------------------
def ref_gcd(self_arr: np.ndarray, other_arr: np.ndarray) -> np.ndarray:
    """
    NumPy 参考实现：
      a     = |trunc(self_arr)|   （向零截断取整 + 取绝对值）
      b     = |trunc(other_arr)|
      out   = gcd(a, b)           （NumPy 整数 GCD）
    返回 float16 数组，形状为 self / other 广播后的形状。
    """
    a = np.abs(np.trunc(self_arr)).astype(np.int64)
    b = np.abs(np.trunc(other_arr)).astype(np.int64)
    g = np.gcd(a, b)  # NumPy 整数 GCD（自动广播）
    return g.astype(np.float16)


# ---------------------------------------------------------------------------
# 算子调用（集中封装，便于按实际注册方式替换）
# ---------------------------------------------------------------------------
def call_gcd123(self_np: np.ndarray, other_np: np.ndarray) -> np.ndarray:
    """
    调用 gcd123 自定义算子，返回 numpy 输出。

    默认走 torch + torch_npu 路径：
      - 将输入搬到 NPU；
      - 以算子注册名 Gcd123 调用（两个输入，一个输出）；
      - 结果搬回 CPU 并转为 numpy。
    """
    try:
        import torch
        import torch_npu  # noqa: F401  触发 NPU 后端加载
    except Exception as exc:  # pragma: no cover - 环境相关
        raise RuntimeError(
            "未检测到 torch / torch_npu，无法在 NPU 上调用算子。"
            "请安装与 CANN 匹配的环境后重试，或使用 --ref-only 仅自检参考实现。"
        ) from exc

    s = torch.from_numpy(np.ascontiguousarray(self_np)).to("npu")
    o = torch.from_numpy(np.ascontiguousarray(other_np)).to("npu")

    # 方式 A：通过 torch_npu 自定义算子接口（按注册名调用）
    try:
        out = torch_npu.npu_custom_op("Gcd123", s, o)
    except Exception:
        # 方式 B：通过 torch 算子库（若算子已注册进 torch.ops.npu）
        out = torch.ops.npu.Gcd123(s, o)

    return out.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------
def build_cases() -> list:
    """构造多组测试输入（覆盖相同 Shape / 逐维广播 / 0 / 负数 / 小数）。"""
    rng = np.random.default_rng(seed=20261129)

    def rand_int(shape, low=1, high=100):
        return rng.integers(low, high, size=shape).astype(np.float16)

    cases = []

    # 1. 相同 Shape
    cases.append((
        "same_shape[2,3,4,5]",
        rand_int((2, 3, 4, 5)),
        rand_int((2, 3, 4, 5)),
    ))

    # 2. 广播：self 退化为 [1,1,1,5]
    cases.append((
        "broadcast_self[1,1,1,5]x[2,3,4,5]",
        rand_int((1, 1, 1, 5)),
        rand_int((2, 3, 4, 5)),
    ))

    # 3. 广播：逐维（[2,1,4,1] x [2,3,4,5] -> [2,3,4,5]）
    cases.append((
        "broadcast_dims[2,1,4,1]x[2,3,4,5]",
        rand_int((2, 1, 4, 1)),
        rand_int((2, 3, 4, 5)),
    ))

    # 4. 广播：双向（[4,1,1,1] x [1,3,1,5] -> [4,3,1,5]）
    cases.append((
        "broadcast_both[4,1,1,1]x[1,3,1,5]",
        rand_int((4, 1, 1, 1)),
        rand_int((1, 3, 1, 5)),
    ))

    # 5. 含 0（gcd(0, n)=n, gcd(0, 0)=0）
    z_self = np.zeros((1, 1, 1, 6), dtype=np.float16)
    z_other = np.arange(6, dtype=np.float16).reshape((1, 1, 1, 6))
    cases.append(("zeros[1,1,1,6]", z_self, z_other))

    # 6. 负数（按绝对值参与计算）
    neg_self = rand_int((1, 1, 2, 4)).astype(np.float16)
    neg_self = -neg_self
    cases.append(("negatives[1,1,2,4]", neg_self, rand_int((1, 1, 2, 4))))

    # 7. 小数（向零截断后取整）
    frac_self = (rng.integers(1, 50, size=(1, 1, 1, 8)).astype(np.float32)
                 + rng.uniform(0, 1, size=(1, 1, 1, 8))).astype(np.float16)
    frac_other = (rng.integers(1, 50, size=(1, 1, 1, 8)).astype(np.float32)
                  + rng.uniform(0, 1, size=(1, 1, 1, 8))).astype(np.float16)
    cases.append(("fractional[1,1,1,8]", frac_self, frac_other))

    return cases


# ---------------------------------------------------------------------------
# 参考实现自检（无需 NPU）
# ---------------------------------------------------------------------------
def self_test_reference() -> bool:
    """用手工可验证的数值校验参考实现的正确性。"""
    checks = [
        # (self, other, 期望 gcd)
        (np.array([12.0], dtype=np.float16), np.array([8.0], dtype=np.float16), 4),
        (np.array([0.0], dtype=np.float16), np.array([5.0], dtype=np.float16), 5),
        (np.array([7.0], dtype=np.float16), np.array([0.0], dtype=np.float16), 7),
        (np.array([0.0], dtype=np.float16), np.array([0.0], dtype=np.float16), 0),
        (np.array([-12.0], dtype=np.float16), np.array([8.0], dtype=np.float16), 4),
        (np.array([12.7], dtype=np.float16), np.array([8.2], dtype=np.float16), 4),
        (np.array([21.0], dtype=np.float16), np.array([14.0], dtype=np.float16), 7),
    ]
    ok = True
    for s, o, expected in checks:
        got = int(ref_gcd(s, o).reshape(-1)[0])
        status = "OK" if got == expected else "FAIL"
        if got != expected:
            ok = False
        print("  [ref] gcd({}, {}) = {} (expect {})  {}".format(
            float(s.reshape(-1)[0]), float(o.reshape(-1)[0]), got, expected, status))
    return ok


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="gcd123 算子功能验证")
    parser.add_argument("--ref-only", action="store_true",
                        help="仅自检参考实现（无需 NPU / 已构建算子）")
    args = parser.parse_args()

    print("=" * 60)
    print("gcd123 功能验证")
    print("=" * 60)

    print("[1/3] 参考实现自检 ...")
    if not self_test_reference():
        print("[FAIL] 参考实现自检未通过。")
        return 1
    print("[OK] 参考实现自检通过。")

    if args.ref_only:
        print("[SKIP] --ref-only 模式：跳过 NPU 算子调用。")
        print("验证结果：参考实现正确。")
        return 0

    print("[2/3] 构造测试用例 ...")
    cases = build_cases()
    for name, s, o in cases:
        print("  - {}  self={}  other={}".format(name, s.shape, o.shape))

    print("[3/3] 调用算子并与参考结果对比 ...")
    all_pass = True
    for name, s, o in cases:
        expected = ref_gcd(s, o)
        try:
            got = call_gcd123(s, o)
        except Exception as exc:
            print("  [SKIP/ERR] {}: 调用算子失败：{}".format(name, exc))
            all_pass = False
            continue

        shape_ok = (got.shape == expected.shape)
        close = bool(np.allclose(got.astype(np.float32),
                                 expected.astype(np.float32),
                                 rtol=0.0, atol=0.0))
        passed = shape_ok and close
        all_pass = all_pass and passed
        print("  [{}] {}  shape={} (expect {})  allclose={}".format(
            "PASS" if passed else "FAIL",
            name, got.shape, expected.shape, close))

    print("=" * 60)
    if all_pass:
        print("验证结果：全部通过 (ALL PASS)")
        return 0
    print("验证结果：存在失败 (FAIL)")
    return 1


if __name__ == "__main__":
    sys.exit(main())

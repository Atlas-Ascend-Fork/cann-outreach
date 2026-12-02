# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
gcd123 自定义算子验证脚本
=========================

在随机 float16 [N4, N3, N2, N1] 张量上验证自定义算子 z = gcd(self, other)
与 numpy 参考结果的一致性（self 与 other 满足 Broadcast 关系）。

前置条件:
  1. bash build.sh <soc_version>
  2. bash scripts/install_custom.sh <soc_version>
  3. 已 source CANN 环境（source .../set_env.sh）

用法:
  python3 scripts/test_gcd123.py [--N4 2] [--N3 3] [--N2 2] [--N1 4] [--seed 42]
"""

import argparse
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="gcd123 自定义算子验证脚本")
    parser.add_argument("--N4", type=int, default=2, help="第 1 维 N4（默认 2）")
    parser.add_argument("--N3", type=int, default=3, help="第 2 维 N3（默认 3）")
    parser.add_argument("--N2", type=int, default=2, help="第 3 维 N2（默认 2）")
    parser.add_argument("--N1", type=int, default=4, help="第 4 维 N1（默认 4）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    return parser.parse_args()


def gcd_ref(a, b):
    """numpy 参考实现: 逐元素求最大公约数（按非负整数语义）"""
    a = np.abs(a.astype(np.int64))
    b = np.abs(b.astype(np.int64))
    b = np.where(b == 0, a, b)
    a = np.where(b == 0, a, b * 0 + a)  # 保证 gcd(a, 0) = a
    while True:
        mask = b != 0
        if not mask.any():
            break
        a, b = np.where(mask, b, a), np.where(mask, a % np.where(mask, b, 1), b)
    return a.astype(np.float16)


def main():
    args = parse_args()
    shape = (args.N4, args.N3, args.N2, args.N1)

    # ---------- 1. 构造满足 Broadcast 关系的随机输入（非负整数, float16 可精确表示） ----------
    rng = np.random.default_rng(args.seed)
    self_shape = list(shape)
    other_shape = list(shape)
    # 随机将 other 的部分维度收缩为 1，构造 Broadcast 关系
    for i in range(4):
        if rng.integers(0, 2) == 0:
            other_shape[i] = 1
    self_np = rng.integers(1, 101, size=self_shape).astype(np.float16)
    other_np = rng.integers(1, 101, size=other_shape).astype(np.float16)
    ref_out = gcd_ref(np.broadcast_to(self_np, shape), np.broadcast_to(other_np, shape))

    print(f"gcd123 验证: self.shape={self_shape}, other.shape={other_shape}, "
          f"out.shape={shape}, dtype=float16, format=ND")

    # ---------- 2. 加载 MindSpore 与自定义算子 ----------
    try:
        import mindspore as ms
        from mindspore import Tensor
    except ImportError:
        print("[FAIL] 未安装 mindspore，验证脚本需要 MindSpore（pip install mindspore）")
        sys.exit(2)

    try:
        gcd123_op = getattr(ms.ops, "gcd123")
    except AttributeError:
        print("[FAIL] 未检测到自定义算子 gcd123，请先执行 scripts/install_custom.sh 并重新拉起进程")
        sys.exit(2)

    # ---------- 3. 运行算子 ----------
    ms.set_context(device_target="Ascend")
    self_t = Tensor(self_np)
    other_t = Tensor(other_np)
    out_t = gcd123_op(self_t, other_t)
    out_np = out_t.asnumpy()

    # ---------- 4. 与参考结果比对 ----------
    if out_np.shape != ref_out.shape:
        print(f"[FAIL] 输出 shape 不一致: 期望 {ref_out.shape}, 实际 {out_np.shape}")
        sys.exit(1)
    if not np.array_equal(out_np.astype(np.int64), ref_out.astype(np.int64)):
        diff_num = int(np.sum(out_np.astype(np.int64) != ref_out.astype(np.int64)))
        print(f"[FAIL] gcd123 验证失败，不一致元素数: {diff_num}")
        sys.exit(1)

    print("[PASS] gcd123 验证通过")
    sys.exit(0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 自定义算子验证脚本

验证流程:
  1. 加载已编译的 atanh 自定义算子插件
  2. 生成 4 维 [N4, N3, N2, N1] float16 输入数据
     （值域满足 AscendC 数学库 Atanh 接口约束: (-0.99, -0.001) ∪ (0.001, 0.99)）
  3. 在 NPU 上调用算子得到输出
  4. 与 numpy 参考实现（arctanh）对比并给出通过结论

用法:
  python scripts/verify_atanh.py --plugin <自定义算子插件 .so 路径> \
      [--shape N4 N3 N2 N1] [--seed 42]

环境要求:
  - 已安装 torch / torch_npu 的 CANN 运行环境，且 NPU 设备可用
  - 算子已编译完成并生成插件
"""

import argparse
import os
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="验证 atanh 自定义算子")
    parser.add_argument("--plugin", required=True,
                        help="已编译的自定义算子插件 .so 路径")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 8, 4, 16],
                        metavar=("N4", "N3", "N2", "N1"),
                        help="4 维输入 shape，默认 4 8 4 16")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--atol", type=float, default=1e-2, help="绝对误差容限")
    parser.add_argument("--rtol", type=float, default=1e-2, help="相对误差容限")
    return parser.parse_args()


def gen_input(shape, seed):
    """生成随机输入，值域位于 (-0.99, -0.001) ∪ (0.001, 0.99)"""
    rng = np.random.default_rng(seed)
    size = int(np.prod(shape))
    neg = rng.uniform(-0.99, -0.001, size // 2)
    pos = rng.uniform(0.001, 0.99, size - size // 2)
    data = np.concatenate([neg, pos])
    rng.shuffle(data)
    return data.reshape(shape).astype(np.float32)


def main():
    args = parse_args()

    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as exc:
        print(f"[verify][error] 缺少依赖: {exc}")
        print("[verify][error] 请在 CANN 运行环境中安装 torch / torch_npu，"
              "并确认 NPU 设备可用")
        sys.exit(2)

    plugin = os.path.abspath(args.plugin)
    if not os.path.isfile(plugin):
        print(f"[verify][error] 插件不存在: {plugin}")
        sys.exit(2)

    # 1. 加载自定义算子插件
    torch.load_custom_plugin(plugin)
    print(f"[verify] 插件已加载: {plugin}")

    # 2. 生成输入数据
    x_cpu = gen_input(args.shape, args.seed)
    x = torch.from_numpy(x_cpu).to(torch.float16).to("npu")

    # 3. 调用算子（OpType: AtanhCustom；部分插件注册名使用下划线命名，
    #    此处两种名称均尝试）
    try:
        y = torch.ops.custom.AtnhCustom(x)
    except Exception:
        y = torch.ops.custom.athanh_custom(x)

    # 4. 与 numpy 参考实现对比
    ref = np.arctanh(x_cpu)
    got = y.cpu().numpy().astype(np.float32)

    abs_err = np.abs(got - ref)
    rel_err = abs_err / (np.abs(ref) + 1e-6)
    n_pass = int(np.sum((abs_err <= args.atol) | (rel_err <= args.rtol)))
    n_total = int(ref.size)

    print(f"[verify] shape    = {args.shape}")
    print("[verify] dtype    = float16, format = ND")
    print(f"[verify] 元素数   = {n_total}")
    print(f"[verify] 最大绝对误差 = {abs_err.max():.6f}")
    print(f"[verify] 平均绝对误差 = {abs_err.mean():.6f}")
    print(f"[verify] 通过     = {n_pass}/{n_total}")

    if n_pass == n_total:
        print("[verify] PASS")
        sys.exit(0)
    print("[verify] FAIL")
    sys.exit(1)


if __name__ == "__main__":
    main()

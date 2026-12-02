#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本
========================

功能：
    在 NPU 上运行 add_custom 自定义算子（z = x + y），
    并与 CPU 参考实现的结果进行对比，输出是否通过。

前置条件：
    1. 已完成算子工程编译（bash build.sh）并部署算子包，
       且已设置环境变量 ASCEND_CUSTOM_OPP_PATH 指向算子包安装目录；
    2. 已安装与 CANN 版本匹配的 torch 与 torch_npu；
    3. 算子已按 torch 适配方式注册（torch.ops.add_custom.add_custom）。

用法：
    python run_test.py                  # 默认 shape [1024, 1024]
    python run_test.py --shape 4 8      # 指定输入 shape [N2, N1]
    python run_test.py --device npu:0   # 指定 NPU 设备
"""

import argparse
import sys

import numpy as np

DEFAULT_SHAPE = (1024, 1024)
# float16 精度下的容差
ATOL = 1e-2
RTOL = 1e-2


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    parser.add_argument("--shape", nargs=2, type=int, default=list(DEFAULT_SHAPE),
                        metavar=("N2", "N1"), help="输入张量shape [N2, N1]，默认 1024 1024")
    parser.add_argument("--device", type=str, default="npu:0", help="NPU设备，默认 npu:0")
    parser.add_argument("--seed", type=int, default=42, help="随机数种子，默认 42")
    return parser.parse_args()


def check_env():
    """检查 NPU 环境是否可用"""
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as exc:
        print(f"[ERROR] torch / torch_npu 未安装或版本不匹配: {exc}")
        print("请先安装与CANN版本匹配的 torch 与 torch_npu。")
        sys.exit(2)

    if not torch.npu.is_available():
        print("[ERROR] 未检测到可用NPU设备，请检查CANN驱动与环境。")
        sys.exit(2)
    return torch


def call_custom_op(torch, x, y):
    """调用 add_custom 自定义算子（需算子已完成torch适配注册）"""
    try:
        return torch.ops.add_custom.add_custom(x, y)
    except Exception as exc:
        print(f"[ERROR] 调用 add_custom 算子失败: {exc}")
        print("请确认：")
        print("  1. 算子工程已编译并部署（bash build.sh，并安装生成的算子包）；")
        print("  2. 已设置环境变量 ASCEND_CUSTOM_OPP_PATH 指向算子包安装目录；")
        print("  3. 算子已完成torch适配并注册为 torch.ops.add_custom.add_custom。")
        sys.exit(3)


def main():
    args = parse_args()
    torch = check_env()

    n2, n1 = args.shape
    np.random.seed(args.seed)
    print(f"[INFO] shape = [{n2}, {n1}], dtype = float16, device = {args.device}")

    # 生成随机输入
    x_cpu = torch.from_numpy(np.random.randn(n2, n1).astype(np.float32)).half()
    y_cpu = torch.from_numpy(np.random.randn(n2, n1).astype(np.float32)).half()

    # 搬运到 NPU
    x = x_cpu.to(args.device)
    y = y_cpu.to(args.device)

    # NPU 上调用自定义算子
    z_npu = call_custom_op(torch, x, y)
    torch.npu.synchronize(device=args.device)

    # 搬回 CPU 并与参考实现对比
    z_cpu = z_npu.cpu().float()
    z_ref = (x_cpu.float() + y_cpu.float())

    diff = (z_cpu - z_ref).abs()
    max_abs_err = diff.max().item()
    max_rel_err = (diff / z_ref.abs().clamp_min(1e-6)).max().item()

    print(f"[INFO] max absolute error = {max_abs_err:.6f}")
    print(f"[INFO] max relative error = {max_rel_err:.6f}")

    if torch.allclose(z_cpu, z_ref, atol=ATOL, rtol=RTOL):
        print("[PASS] add_custom 算子验证通过: z = x + y")
        sys.exit(0)
    else:
        print(f"[FAIL] add_custom 算子验证失败 (atol={ATOL}, rtol={RTOL})")
        sys.exit(1)


if __name__ == "__main__":
    main()

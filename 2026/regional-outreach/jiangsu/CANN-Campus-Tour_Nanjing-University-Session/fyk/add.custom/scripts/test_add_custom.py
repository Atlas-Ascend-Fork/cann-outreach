#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本
========================

功能   : 在昇腾 NPU 上运行 add_custom 算子 (z = x + y)，并与 CPU 参考结果对比，
         校验逐元素加法的正确性。
输入   : x, y —— 2 维 float16, ND
输出   : z    —— 2 维 float16, ND

依赖   : torch, torch_npu, CANN (已 source set_env.sh)

用法   :
    source scripts/setup_env.sh          # 先加载 CANN 环境
    python scripts/test_add_custom.py    # 运行验证

校验指标:
    - max_abs_err : 最大绝对误差
    - rel_err     : 相对误差 (max_abs_err / max(|ref|))
    - allclose    : torch.allclose(z, ref, 容差)
    当 allclose 为 True 时判定 PASS。

说明   :
    - 算子的实际调用入口封装在 call_add_custom() 中。请按你的算子注册/接入方式
      调整该函数 (见函数内注释)。其余验证逻辑保持不变。
    - 未安装算子时，可先运行 --ref-only 仅检查参考实现逻辑是否可用。
"""

import argparse
import os
import sys

import torch


# ------------------------------------------------------------------------------
# NPU 环境初始化
# ------------------------------------------------------------------------------
def setup_npu(device_id: int = 0) -> str:
    """初始化 NPU 设备，返回设备字符串 'npu:<id>'。"""
    import torch_npu  # noqa: F401  (导入以完成 torch_npu 与 CANN 的初始化)

    if not torch_npu.npu.is_available():
        raise RuntimeError("NPU 不可用，请确认 CANN 环境已加载且 NPU 硬件/驱动正常。")

    torch_npu.npu.set_device(device_id)
    device = f"npu:{device_id}"
    print(f"[test] NPU 可用，已设置默认设备: {device}")
    return device


# ------------------------------------------------------------------------------
# 算子调用入口 (按实际注册/接入方式调整此函数)
# ------------------------------------------------------------------------------
def call_add_custom(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    调用 add_custom 算子，返回 z = x + y。

    请根据你的算子接入方式，将下面 return 语句替换为对应调用，例如:

      1) 算子已注册为 torch 自定义算子 (torch.ops 域 = 'add_custom'):
             return torch.ops.add_custom.add_custom(x, y)

      2) 通过自定义 autograd 函数封装:
             return AddCustomFn.apply(x, y)

      3) 通过 CANN 图 (GE graph) 构建并执行，把结果搬回 torch 张量后返回。

    输入 x, y 必须是 float16 且已在 NPU 上。
    """
    # TODO: 按实际接入方式替换为真实的算子调用
    return torch.ops.add_custom.add_custom(x, y)


# ------------------------------------------------------------------------------
# 单组形状验证
# ------------------------------------------------------------------------------
def run_one_case(shape, device: str, seed: int = 0) -> bool:
    """对一组 2 维形状执行一次验证，返回是否通过。"""
    g = torch.Generator(device="cpu").manual_seed(seed)

    # 输入数据 (float16, 2 维 ND)
    x_cpu = torch.randn(shape, generator=g, dtype=torch.float32).to(torch.float16)
    y_cpu = torch.randn(shape, generator=g, dtype=torch.float32).to(torch.float16)

    # 参考结果: 用 float32 计算避免 float16 累积误差，作为高精度基准
    ref_cpu = (x_cpu.float() + y_cpu.float())

    # 搬到 NPU 并调用算子
    x = x_cpu.to(device)
    y = y_cpu.to(device)
    z = call_add_custom(x, y)
    torch_npu.npu.synchronize()

    # 搬回 CPU 比较 (用 float32 比较)
    z_cpu = z.cpu().float()
    ref_cpu = ref_cpu.cpu().float()

    max_abs_err = (z_cpu - ref_cpu).abs().max().item()
    denom = ref_cpu.abs().max().item()
    rel_err = max_abs_err / denom if denom != 0 else 0.0
    ok = bool(torch.allclose(z_cpu, ref_cpu, atol=1e-2, rtol=1e-2))

    print(f"  shape={list(shape):<16} max_abs_err={max_abs_err:.6e} "
          f"rel_err={rel_err:.3e} allclose={ok}")
    return ok


# ------------------------------------------------------------------------------
# 主流程
# ------------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="add_custom operator verification")
    parser.add_argument("--device", type=int, default=0, help="NPU 设备号 (默认 0)")
    parser.add_argument(
        "--shapes",
        type=str,
        default="[2,16],[32,32],[128,256],[1,1024],[512,128]",
        help="待验证的 2 维形状，逗号分隔，形如 [N2,N1]",
    )
    parser.add_argument("--ref-only", action="store_true",
                        help="仅生成参考数据并自洽检查 (不真正调用算子，用于环境自检)")
    args = parser.parse_args()

    # 解析形状列表
    shapes = []
    for s in args.shapes.split(","):
        s = s.strip().strip("[]")
        if not s:
            continue
        shapes.append([int(v) for v in s.split()])

    if args.ref_only:
        # 仅环境自检: 验证 torch/torch_npu 可用、参考逻辑正确
        device = setup_npu(args.device)
        x = torch.randn(shapes[0], dtype=torch.float16).to(device)
        y = torch.randn(shapes[0], dtype=torch.float16).to(device)
        z = (x.float() + y.float()).to(torch.float16)
        torch_npu.npu.synchronize()
        print(f"[test] ref-only 自检通过, NPU 上 x+y shape={list(z.shape)}")
        return 0

    device = setup_npu(args.device)
    print(f"[test] 开始验证 {len(shapes)} 组形状 ...")

    all_pass = True
    for i, shape in enumerate(shapes):
        try:
            ok = run_one_case(shape, device, seed=i)
        except Exception as e:  # noqa: BLE001
            print(f"  shape={list(shape)} ERROR: {e}")
            ok = False
        all_pass = all_pass and ok

    print("=" * 50)
    if all_pass:
        print("[test] RESULT: PASS  (add_custom 逐元素加法验证通过)")
        return 0
    else:
        print("[test] RESULT: FAIL  (存在未通过用例，请检查上方误差输出)")
        return 1


if __name__ == "__main__":
    sys.exit(main())

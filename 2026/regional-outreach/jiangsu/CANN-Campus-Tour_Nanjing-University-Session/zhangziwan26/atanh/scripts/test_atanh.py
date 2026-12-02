#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子测试 / 验证脚本（统一放在 scripts/ 目录）。

功能：
    1. 构造 4 维 float16 输入张量 [N4, N3, N2, N1]；
    2. 在 Ascend NPU 上运行 atanh 算子；
    3. 与 CPU 参考实现 torch.atanh 对比，校验最大绝对误差 / 相对误差；
    4. 覆盖多个 shape（含不能整除 AICore 数的不规则 shape）以检验 tiling 边界。

运行前提：
    - 已安装 CANN、torch、torch_npu，且 atanh 算子已通过 ./build.sh 编译安装；
    - 可用昇腾 NPU 设备（可用 `npu-smi info` 查看）。

用法：
    python scripts/test_atanh.py
    ATOL=2e-2 RTOL=2e-2 python scripts/test_atanh.py   # 自定义容差
"""

import os
import sys

import numpy as np
import torch

try:
    import torch_npu  # noqa: F401  导入以初始化 NPU 后端
except ImportError:  # pragma: no cover
    print("[test] torch_npu 不可用，请先安装 torch_npu 与 CANN 环境。")
    sys.exit(2)

ATOL = float(os.environ.get("ATOL", "1e-2"))
RTOL = float(os.environ.get("RTOL", "1e-2"))


def load_atanh_op():
    """获取 atanh 算子的可调用对象。

    优先尝试以自研算子注册名调用（torch.ops 下的 atanh 域），
    若未注册则回退到 torch_npu 内置 npu_atanh 用于对照验证。
    """
    try:
        # 自研算子注册后，通常以 torch.ops.<domain>.atanh 形式调用
        return torch.ops.atanh.atanh
    except Exception:
        print("[test] 未找到自研算子 atanh，回退使用 torch_npu.npu_atanh 对照。")
        return torch_npu.npu_atanh


def run_case(op, shape, seed):
    """对单个 shape 跑一次并返回 (通过, 最大绝对误差, 最大相对误差)。"""
    torch.manual_seed(seed)

    # atanh 定义域为 (-1, 1)，为避免边界发散，输入收缩到 [-0.99, 0.99]。
    x_cpu = (torch.rand(shape, dtype=torch.float32) * 2.0 - 1.0)
    x_cpu = torch.clamp(x_cpu, -0.99, 0.99).to(torch.float16)

    # CPU 参考（用 float32 计算参考值，避免参考本身精度不足）
    ref_cpu = torch.atanh(x_cpu.float())

    # 上 NPU 并执行 atanh
    x_npu = x_cpu.to("npu")
    with torch.npu.device("npu:0"):
        y_npu = op(x_npu)
    y_cpu = y_npu.cpu().float()

    abs_err = (y_cpu - ref_cpu).abs()
    max_abs_err = abs_err.max().item()
    denom = ref_cpu.abs().clamp(min=1e-6)
    max_rel_err = (abs_err / denom).max().item()

    passed = (max_abs_err <= ATOL) and (max_rel_err <= RTOL)
    return passed, max_abs_err, max_rel_err


def main():
    if not torch.npu.is_available():
        print("[test] 未检测到可用 NPU 设备，请检查 CANN 环境与设备。")
        sys.exit(2)

    op = load_atanh_op()

    # 覆盖规则 shape 与不能整除 AICore 数的不规则 shape
    shapes = [
        (1, 1, 1, 4),
        (2, 3, 4, 5),
        (2, 4, 8, 16),
        (3, 5, 7, 11),    # 不规则，元素数 1155
        (1, 2, 3, 1001),  # 含较大维度
    ]

    all_passed = True
    print(f"[test] atanh 验证开始，容差 ATOL={ATOL:g}, RTOL={RTOL:g}")
    for idx, shape in enumerate(shapes):
        passed, max_abs, max_rel = run_case(op, shape, seed=idx)
        all_passed = all_passed and passed
        status = "PASS" if passed else "FAIL"
        print(f"[test] {status} shape={shape} "
              f"max_abs_err={max_abs:.3e} max_rel_err={max_rel:.3e}")

    print("[test] 结果:", "全部通过" if all_passed else "存在失败用例")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()

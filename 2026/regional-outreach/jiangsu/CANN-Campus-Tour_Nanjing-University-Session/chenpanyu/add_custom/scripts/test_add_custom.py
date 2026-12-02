#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本
=======================

功能：
    验证 add_custom 算子（z = x + y，float16，ND，2 维 [N2, N1]）的正确性。

验证流程：
    1. 生成随机 2 维 float16 张量 x、y（shape [N2, N1]）；
    2. 在 CPU 上用 float32 累加计算参考结果 z_ref，再转回 float16；
    3. 将 x、y 上传到 NPU，调用已安装的 add_custom 算子得到 z_npu；
    4. 比较 z_npu 与 z_ref，输出误差与 PASS / FAIL 结论。

用法：
    python3 scripts/test_add_custom.py
    python3 scripts/test_add_custom.py --n2 512 --n1 1024 --seed 42

前置条件（NPU 路径需要）：
    1. 已配置 CANN 环境：source /usr/local/Ascend/ascend-toolkit/set_env.sh
    2. 已编译算子：./build.sh
    3. 已将算子产物安装到 CANN 算子库路径（见 README.md“算子安装”一节）

说明：
    若当前环境未安装 torch_npu 或算子未部署，脚本会跳过 NPU 路径，
    仅输出 CPU 参考结果并给出部署指引，不影响参考计算本身的验证。
"""
import argparse
import sys

import numpy as np

# float16 逐元素加法理论上是精确的（无累加误差），
# 仅需容忍极端取值下的上溢差异，此处使用较宽松的容差。
ATOL = 1e-2
RTOL = 1e-2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="add_custom operator correctness test")
    parser.add_argument("--n2", type=int, default=512, help="第 0 维大小 N2（默认 512）")
    parser.add_argument("--n1", type=int, default=1024, help="第 1 维大小 N1（默认 1024）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    return parser.parse_args()


def make_inputs(n2: int, n1: int, seed: int):
    """生成 float16 随机输入张量（numpy）"""
    rng = np.random.default_rng(seed)
    # 取值范围 [-10, 10)，保证 float16 不溢出（half 最大约 65504）
    x = rng.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float32).astype(np.float16)
    y = rng.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float32).astype(np.float16)
    return x, y


def cpu_reference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CPU 参考结果：float32 累加后转回 float16"""
    return (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)


def run_cpu_check(n2: int, n1: int, seed: int) -> np.ndarray:
    """CPU 路径：生成输入并计算参考结果"""
    x, y = make_inputs(n2, n1, seed)
    z_ref = cpu_reference(x, y)
    print(f"[CPU ] shape=[{n2}, {n1}] dtype=float16 seed={seed}")
    print(f"[CPU ] x[0,:3]={x[0, :3]}  y[0,:3]={y[0, :3]}  z_ref[0,:3]={z_ref[0, :3]}")
    return z_ref


def run_npu_check(n2: int, n1: int, seed: int) -> bool:
    """NPU 路径：调用已安装的 add_custom 算子并与参考结果比较"""
    try:
        import torch
        import torch_npu  # noqa: F401  触发 torch_npu 初始化
    except ImportError as exc:
        print(f"[NPU ] 跳过：缺少 torch / torch_npu（{exc}）")
        print("[NPU ] 部署指引：")
        print("[NPU ]   1. 安装与 CANN 版本匹配的 torch_npu；")
        print("[NPU ]   2. 按 README.md 将 build/ 下产物安装到 CANN 算子库路径；")
        print("[NPU ]   3. 重新执行本脚本。")
        return False

    try:
        device = "npu:0"
        x = torch.from_numpy(make_inputs(n2, n1, seed)[0]).to(device)
        y = torch.from_numpy(make_inputs(n2, n1, seed)[1]).to(device)

        # 调用自定义算子：算子已注册到 CANN 算子库后，
        # torch_npu 会暴露为 torch.ops.npu.add_custom（名称与算子名一致）。
        op = getattr(getattr(torch.ops, "npu", None), "add_custom", None)
        if op is None:
            print("[NPU ] 跳过：未找到 torch.ops.npu.add_custom，请先按 README 安装算子")
            return False

        z_npu = op(x, y)
        z_ref = torch.from_numpy(cpu_reference(
            make_inputs(n2, n1, seed)[0], make_inputs(n2, n1, seed)[1]
        )).to(device)
    except Exception as exc:  # noqa: BLE001
        print(f"[NPU ] 算子调用失败：{exc}")
        print("[NPU ] 请确认算子已编译（./build.sh）并按 README 安装到算子库路径")
        return False

    max_abs_diff = float((z_npu.float() - z_ref.float()).abs().max().item())
    passed = bool(torch.allclose(z_npu.float(), z_ref.float(), atol=ATOL, rtol=RTOL))
    print(f"[NPU ] max_abs_diff={max_abs_diff:.6f}")
    print(f"[NPU ] {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    args = parse_args()
    if args.n2 <= 0 or args.n1 <= 0:
        print("参数错误：--n2 / --n1 必须为正整数")
        return 2

    print("=" * 60)
    print("add_custom 算子验证（z = x + y, float16, ND, 2D）")
    print("=" * 60)

    run_cpu_check(args.n2, args.n1, args.seed)

    npu_ok = run_npu_check(args.n2, args.n1, args.seed)
    if npu_ok:
        print("=" * 60)
        print("验证结果：PASS")
        return 0
    print("=" * 60)
    print("验证结果：CPU 参考计算完成；NPU 路径未执行（见上方提示）")
    return 1


if __name__ == "__main__":
    sys.exit(main())

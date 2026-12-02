#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Relu 算子正确性验证脚本（torch + torch_npu）

前提条件:
  1. 算子包已编译并安装: bash build.sh && ./build/custom_opp_*.run
     （自定义路径安装需先 source <path>/vendors/customize/bin/set_env.bash）
  2. 已安装 numpy / torch / torch_npu，且 NPU 设备可用

验证流程:
  1. 生成随机 4 维 float16 输入数据（含负值），上传 NPU；
  2. 通过 torch.ops.atb.relu(x) 调用自定义 Relu 算子；
  3. 结果搬回 Host，与参考实现 torch.relu 逐元素比对。

用法:
  python scripts/test_relu.py
"""

import sys


def run_case(shape, op_func, case_index):
    """对单个 shape 执行算子调用并与参考结果比对，返回是否通过。"""
    import torch

    x_cpu = torch.randn(shape, dtype=torch.float16)  # 随机数据，包含负值
    x_npu = x_cpu.to("npu")
    y_npu = op_func(x_npu)  # 调用自定义 Relu 算子
    y_cpu = y_npu.cpu()
    golden = torch.relu(x_cpu)  # Host 侧参考结果

    if y_cpu.shape != golden.shape:
        print(f"[FAIL] case{case_index} shape={shape}: 输出 shape {tuple(y_cpu.shape)} 与输入 {shape} 不一致")
        return False

    max_abs_diff = (y_cpu - golden).abs().max().item()
    match = torch.equal(y_cpu, golden)
    if match:
        print(f"[PASS] case{case_index} shape={shape}: 逐元素一致, max_abs_diff=0")
    else:
        mismatch = (y_cpu != golden).sum().item()
        print(f"[FAIL] case{case_index} shape={shape}: max_abs_diff={max_abs_diff}, 不一致元素个数={mismatch}")
    return match


def main():
    try:
        import torch
        import torch_npu  # noqa: F401  加载昇腾 NPU 支持
    except ImportError as exc:
        print(f"[FAIL] 缺少 torch / torch_npu 环境，无法执行验证: {exc}")
        return 1

    if not torch.npu.is_available():
        print("[FAIL] NPU 设备不可用，无法执行验证（请确认设备正常且已 source CANN 环境）")
        return 1

    # 自定义算子通过 atb 命名空间调用，算子名为注册名的小写形式
    if not hasattr(torch.ops.atb, "relu"):
        print("[FAIL] torch.ops.atb.relu 不可用：请确认算子包已安装且已 source 算子包环境变量")
        return 1

    # 4 维 shape [N4, N3, N2, N1]，元素总数均为 128 的整数倍（见 README 第 6 节约束）
    shapes = [
        (4, 4, 4, 32),   # 2048 个元素
        (2, 2, 2, 16),   # 128 个元素（最小对齐粒度）
        (2, 8, 8, 16),   # 2048 个元素
    ]

    print("Relu 算子正确性验证 (torch + torch_npu)")
    print(f"torch={torch.__version__}")
    all_pass = True
    for i, shape in enumerate(shapes):
        all_pass = run_case(shape, torch.ops.atb.relu, i) and all_pass

    print()
    if all_pass:
        print("ALL PASS: Relu 算子验证通过")
        return 0
    print("FAIL: Relu 算子验证未通过")
    return 1


if __name__ == "__main__":
    sys.exit(main())

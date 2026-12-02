#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_add_custom.py - add_custom 算子功能测试脚本

功能:
    在 NPU 上调用 add_custom 算子 (z = x + y), 将结果与 CPU 参考值对比,
    覆盖多种 2 维 shape (含非 32 字节对齐 shape)。

前置条件:
    1. 已完成算子构建, 并注册算子包:
         export ASCEND_CUSTOM_OPP_PKG0=<工程根目录>/build/opkg
    2. 已安装 torch 与 torch_npu, 且环境已 source CANN set_env.sh
    3. 有可用的 NPU 设备

用法:
    python3 test_add_custom.py
"""

import os
import sys

import torch


def check_env() -> bool:
    """检查运行环境: torch_npu 可导入、算子包已注册、NPU 可用"""
    try:
        import torch_npu  # noqa: F401
    except ImportError as e:
        print(f"[ERROR] torch_npu 导入失败: {e}")
        print("        请确认已安装 torch_npu 并执行 source <CANN工具包>/set_env.sh")
        return False

    if not os.environ.get("ASCEND_CUSTOM_OPP_PKG0"):
        print("[ERROR] 环境变量 ASCEND_CUSTOM_OPP_PKG0 未设置, 无法加载自定义算子包。")
        print("        请先构建算子并执行:")
        print("        export ASCEND_CUSTOM_OPP_PKG0=<工程根目录>/build/opkg")
        return False

    if not torch.npu.is_available():
        print("[ERROR] NPU 不可用, 请检查设备状态 (npu-smi info)。")
        return False

    return True


def call_add_custom(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """调用 add_custom 算子, 兼容不同 torch 版本下的调用方式"""
    if hasattr(torch.ops, "add_custom"):
        return torch.ops.add_custom(x, y)
    return torch.ops.add_custom.add_custom(x, y)


def run_case(shape) -> bool:
    """单个 shape 的测试: 构造输入 -> NPU 调用算子 -> 与 CPU 参考值对比"""
    torch.manual_seed(0)
    # float16 输入数据
    x = torch.randn(*shape).to(torch.float16)
    y = torch.randn(*shape).to(torch.float16)

    # CPU 参考值 (升精度为 float32 对比)
    ref = x.float() + y.float()

    # NPU 上调用算子
    x_npu = x.npu()
    y_npu = y.npu()
    z_npu = call_add_custom(x_npu, y_npu)

    # 校验输出 shape / dtype
    if z_npu.shape != torch.Size(shape):
        print(f"[FAIL] shape={shape}, 输出 shape 错误: {z_npu.shape}, 期望 {shape}")
        return False
    if z_npu.dtype != torch.float16:
        print(f"[FAIL] shape={shape}, 输出 dtype 错误: {z_npu.dtype}, 期望 float16")
        return False

    # 与 CPU 参考值对比 (float16 精度, 允许一定误差)
    out = z_npu.cpu().float()
    max_diff = (out - ref).abs().max().item()
    if not torch.allclose(out, ref, atol=1e-2, rtol=1e-3):
        print(f"[FAIL] shape={shape}, 最大误差={max_diff:.6f}, 超出容差")
        return False

    print(f"[PASS] shape={shape}, 最大误差={max_diff:.6f}")
    return True


def main() -> int:
    if not check_env():
        return 1

    print(f"[INFO] NPU 设备数: {torch.npu.device_count()}")

    # 测试 case: 多种 2 维 shape (含对齐与非对齐)
    cases = [
        (2, 512),
        (4, 1024),
        (8, 2048),
        (3, 1000),
        (16, 4096),
    ]

    passed = 0
    for shape in cases:
        try:
            if run_case(shape):
                passed += 1
        except Exception as e:  # noqa: BLE001 - 测试脚本需捕获并汇报所有异常
            print(f"[FAIL] shape={shape}, 异常: {e}")

    print(f"\n[SUMMARY] {passed}/{len(cases)} 个测试用例通过")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())

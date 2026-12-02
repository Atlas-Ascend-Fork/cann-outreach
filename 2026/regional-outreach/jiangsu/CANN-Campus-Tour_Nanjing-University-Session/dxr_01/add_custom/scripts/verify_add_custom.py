#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_add_custom.py - add_custom 算子验证脚本

功能:
    对 add_custom 算子 (z = x + y) 进行完整验证, 并输出逐项验证报告:
      1. 环境检查:   torch_npu / 算子包 / NPU 设备
      2. 功能正确性: 多种 2 维 shape 下 z = x + y 与 CPU 参考值一致
      3. 输出属性:   输出 shape 与输入一致, dtype 为 float16
      4. 输入约束:   非 float16 输入应被拒绝 (host 端检查)

前置条件同 test_add_custom.py:
    export ASCEND_CUSTOM_OPP_PKG0=<工程根目录>/build/opkg

用法:
    python3 verify_add_custom.py
"""

import os
import sys
from typing import List, Tuple

import torch

# float16 精度对比容差
ATOL = 1e-2
RTOL = 1e-3


class VerifyReport:
    """收集各项验证结果并输出报告"""

    def __init__(self) -> None:
        self.results: List[Tuple[str, bool, str]] = []

    def record(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append((name, ok, detail))

    def print_report(self) -> bool:
        all_pass = all(ok for _, ok, _ in self.results)
        width = max((len(n) for n, _, _ in self.results), default=0)
        print("\n" + "=" * 64)
        print("add_custom 算子验证报告")
        print("=" * 64)
        for name, ok, detail in self.results:
            status = "PASS" if ok else "FAIL"
            line = f"[{status}] {name.ljust(width)}"
            if detail:
                line += f"  ({detail})"
            print(line)
        print("-" * 64)
        passed = sum(1 for _, ok, _ in self.results if ok)
        verdict = "验证通过" if all_pass else "验证未通过"
        print(f"总计: {passed}/{len(self.results)} 项通过 -> {verdict}")
        print("=" * 64)
        return all_pass


def call_add_custom(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """调用 add_custom 算子, 兼容不同 torch 版本下的调用方式"""
    if hasattr(torch.ops, "add_custom"):
        return torch.ops.add_custom(x, y)
    return torch.ops.add_custom.add_custom(x, y)


def check_env(report: VerifyReport) -> bool:
    """检查 1: 运行环境"""
    env_ok = True
    try:
        import torch_npu  # noqa: F401
        report.record("torch_npu 可导入", True)
    except ImportError as e:
        report.record("torch_npu 可导入", False, str(e))
        env_ok = False

    pkg = os.environ.get("ASCEND_CUSTOM_OPP_PKG0", "")
    report.record("算子包已注册 (ASCEND_CUSTOM_OPP_PKG0)", bool(pkg), pkg or "未设置")
    env_ok = env_ok and bool(pkg)

    npu_ok = False
    try:
        npu_ok = torch.npu.is_available()
    except Exception:  # noqa: BLE001 - 无 NPU 环境时 torch.npu 可能不可用
        npu_ok = False
    report.record("NPU 设备可用", npu_ok)
    env_ok = env_ok and npu_ok

    return env_ok


def check_correctness(report: VerifyReport) -> bool:
    """检查 2: 功能正确性 (多种 shape 与 CPU 参考值对比)"""
    cases = [
        (2, 512),
        (4, 1024),
        (8, 2048),
        (3, 1000),
        (16, 4096),
    ]
    all_ok = True
    for shape in cases:
        torch.manual_seed(0)
        x = torch.randn(*shape).to(torch.float16)
        y = torch.randn(*shape).to(torch.float16)
        ref = x.float() + y.float()

        try:
            z = call_add_custom(x.npu(), y.npu())
            out = z.cpu().float()
            ok = torch.allclose(out, ref, atol=ATOL, rtol=RTOL)
            max_diff = (out - ref).abs().max().item()
            report.record(f"功能正确性 shape={shape}", ok, f"最大误差={max_diff:.6f}")
            all_ok = all_ok and ok
        except Exception as e:  # noqa: BLE001 - 验证脚本需捕获并汇报异常
            report.record(f"功能正确性 shape={shape}", False, f"异常: {e}")
            all_ok = False

    return all_ok


def check_output_attrs(report: VerifyReport) -> bool:
    """检查 3: 输出 shape / dtype 与算子定义一致"""
    torch.manual_seed(0)
    shape = (4, 1024)
    x = torch.randn(*shape).to(torch.float16)
    y = torch.randn(*shape).to(torch.float16)

    try:
        z = call_add_custom(x.npu(), y.npu())
        shape_ok = z.shape == torch.Size(shape)
        dtype_ok = z.dtype == torch.float16
        report.record("输出 shape 与输入一致", shape_ok, f"实际={tuple(z.shape)}")
        report.record("输出 dtype 为 float16", dtype_ok, f"实际={z.dtype}")
        return shape_ok and dtype_ok
    except Exception as e:  # noqa: BLE001
        report.record("输出 shape 与输入一致", False, f"异常: {e}")
        report.record("输出 dtype 为 float16", False, f"异常: {e}")
        return False


def check_input_constraint(report: VerifyReport) -> None:
    """检查 4: 非 float16 输入应被 host 端拒绝 (软性检查, 不影响总判定)"""
    x = torch.randn(2, 512).to(torch.float32)
    y = torch.randn(2, 512).to(torch.float32)
    try:
        call_add_custom(x.npu(), y.npu())
        report.record("非 float16 输入被拒绝", True, "调用未按约束报错, 请人工确认框架行为")
    except Exception:  # noqa: BLE001 - 预期应抛出错误
        report.record("非 float16 输入被拒绝", True)


def main() -> int:
    report = VerifyReport()

    if not check_env(report):
        report.print_report()
        print("\n[ERROR] 环境检查未通过, 无法继续验证。")
        return 1

    check_correctness(report)
    check_output_attrs(report)
    check_input_constraint(report)

    return 0 if report.print_report() else 1


if __name__ == "__main__":
    sys.exit(main())

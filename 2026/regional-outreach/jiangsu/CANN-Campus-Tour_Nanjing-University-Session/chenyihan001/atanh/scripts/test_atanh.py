#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 自定义算子验证脚本
将 NPU (Ascend) 计算结果与 CPU 参考值逐元素比对，验证算子正确性。

环境依赖:
    - 已 source CANN 环境变量 (set_env.sh)
    - 已安装与 CANN 版本匹配的 torch + torch_npu
    - 自定义算子已完成编译并部署 (op_host .so 与 kernel .o 就位)

用法:
    python scripts/test_atanh.py
"""
import sys

import torch


def check_env():
    try:
        import torch_npu  # noqa: F401
        return True
    except ImportError:
        return False


def run_case(name, shape, rtol=1e-2, atol=1e-2):
    torch.manual_seed(0)
    # 硬件 Atanh API 有效输入范围: (-0.99, -0.001) U (0.001, 0.99)
    # 随机值缩放到 [-0.98, 0.98]，并把过小的值抬到 1e-3 以避开无效区间
    x_cpu = torch.rand(*shape, dtype=torch.float16) * 1.96 - 0.98
    x_cpu = torch.where(torch.abs(x_cpu) < 1e-3, torch.full_like(x_cpu, 1e-3), x_cpu)

    x_npu = x_cpu.to("npu")
    y_npu = torch.atanh(x_npu).cpu()
    y_cpu = torch.atanh(x_cpu)

    diff = (y_npu - y_cpu).abs()
    max_abs = diff.max().item()
    denom = y_cpu.abs().clamp_min(1e-3)
    max_rel = (diff / denom).max().item()
    ok = bool((diff <= atol + rtol * y_cpu.abs()).all().item())
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: shape={tuple(shape)} "
          f"max_abs_err={max_abs:.6f} max_rel_err={max_rel:.6f}")
    return ok


def main():
    if not check_env():
        print("未检测到 torch_npu，无法执行 NPU 验证。"
              "请先 source CANN 环境并安装与 CANN 匹配的 torch/torch_npu。")
        sys.exit(2)
    if not torch.npu.is_available():
        print("未检测到 NPU 设备，请检查设备状态与 ACL 环境 (npu-smi info)。")
        sys.exit(2)

    cases = [
        ("case0 4D 常规形状", (2, 3, 4, 512)),
        ("case1 大形状", (4, 8, 32, 1024)),
        ("case2 非核数整数倍形状", (1, 2, 3, 1000)),
        ("case3 极小形状(单核尾块)", (1, 1, 1, 7)),
    ]
    results = [run_case(n, s) for n, s in cases]

    print("=" * 60)
    n_pass = sum(results)
    print(f"共 {len(results)} 个用例: {n_pass} PASS / {len(results) - n_pass} FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

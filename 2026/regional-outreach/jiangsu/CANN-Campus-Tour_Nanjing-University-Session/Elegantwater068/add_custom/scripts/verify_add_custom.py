#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

功能：
    验证 add_custom 算子（z = x + y）的计算正确性。
    - 输入 x、y：2 维 [N2, N1]，float16，ND
    - 输出 z   ：2 维 [N2, N1]，float16，ND
    覆盖多种形状，包含“非整块”用例以验证 Kernel 侧的尾部处理逻辑。

运行前提：
    1. 已完成算子构建与安装（见 build.sh / scripts/install.sh）。
    2. 已安装 torch_npu，并完成 Ascend 环境配置（source set_env.sh）。
    3. 已通过算子注册使 add_custom 可被 Python 侧调用（见下方 call_add_custom）。

用法：
    python scripts/verify_add_custom.py
"""

import torch


def call_add_custom(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """调用 add_custom 算子并返回结果张量 z。

    具体绑定方式取决于算子的注册/暴露方式，常见有两种：
      - 方式一：算子已注册为 torch 自定义算子，可直接通过 torch.ops 调用；
      - 方式二：通过 CANN 图引擎构建含该算子的小图并执行。
    此处以方式一为例，请根据实际注册方式调整。
    """
    return torch.ops.add_custom.add_custom(x, y)


def check_case(n2: int, n1: int, dtype=torch.float16, seed: int = 0) -> bool:
    """对给定形状执行一次验证，返回是否通过。"""
    torch.manual_seed(seed)
    x = torch.randn(n2, n1, dtype=dtype, device="npu:0")
    y = torch.randn(n2, n1, dtype=dtype, device="npu:0")

    # 参考结果（PyTorch 原生加法）
    ref = x + y

    # 算子结果
    z = call_add_custom(x, y).to(ref)

    ok = torch.allclose(z, ref, atol=1e-2, rtol=1e-2)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] shape=({n2},{n1}) dtype={dtype}")
    return ok


def main() -> int:
    # 验证用例：覆盖 1x1、常规形状、非整块（尾部）、多整块、多整块+尾部
    cases = [
        (1, 1),
        (4, 8),
        (3, 16),
        (2, 129),      # 非整块，验证尾部处理
        (8, 16384),    # 恰好整数个 block
        (8, 16400),    # 多个 block + 尾部
    ]

    all_ok = True
    for n2, n1 in cases:
        all_ok = check_case(n2, n1) and all_ok

    print("全部用例通过" if all_ok else "存在失败用例")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

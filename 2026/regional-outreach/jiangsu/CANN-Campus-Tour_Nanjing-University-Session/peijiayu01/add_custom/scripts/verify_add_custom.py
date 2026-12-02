#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本。

前置条件：
1. 已在装有 CANN Toolkit 与 Atlas A2 (Ascend 910B) 环境的 Linux 机器上
   执行 build.sh 并通过 scripts/build_and_install.sh 部署算子包；
2. 已安装 torch / torch_npu。

验证方式：
在 NPU 上构造二维 float16 张量 x、y，通过部署的自定义算子 AddCustom
（aclnn 接口，由算子包自动生成）计算 z = x + y，并与 torch_npu 的
内置加法结果逐元素比对。
"""
import sys

import torch
import torch_npu

from torch_npu.contrib import transfer_to_npu  # noqa: F401  将 torch API 映射到 NPU


def run_case(shape):
    x = torch.randn(shape, dtype=torch.float16).npu()
    y = torch.randn(shape, dtype=torch.float16).npu()

    # 调用部署后的自定义算子（aclnnAddCustom，由算子包自动生成）
    z = torch_npu.npu_add_custom(x, y) if hasattr(torch_npu, "npu_add_custom") else None
    if z is None:
        # 部分版本需通过 torch.ops 调用自动生成的单算子接口
        z = torch.ops.add_custom(x, y, out=None)

    expect = x + y
    if not torch.allclose(z, expect, rtol=1e-4, atol=1e-4):
        diff = (z - expect).abs().max().item()
        print(f"[FAIL] shape={shape} max diff={diff}")
        return False
    print(f"[PASS] shape={shape}")
    return True


def main():
    shapes = [[4, 16], [8, 128], [2, 256], [16, 1024]]
    results = [run_case(shape) for shape in shapes]
    ok = all(results)
    print("All cases passed." if ok else "Some cases failed.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

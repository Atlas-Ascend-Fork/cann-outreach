#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AtanhCustom 算子功能测试。

前提：算子已通过 build.sh 编译并安装部署到 CANN 算子库（自定义算子包已加载）。
在装有 torch_npu 的 NPU 环境运行：
    python3 test_atanh_custom.py
"""

import numpy as np
import torch
import torch_npu  # noqa: F401  注册 npu 后端


def run(device="npu"):
    torch.manual_seed(0)
    # 4 维输入 [N4, N3, N2, N1]，float16，ND
    shape = (4, 8, 8, 16)
    # 定义域 x ∈ (-1, 1)，避开奇点
    x = (torch.rand(shape, dtype=torch.float16) * 1.6 - 0.8).to(device)

    # 调用自定义算子（部署后注册进 CANN 算子库）
    y = torch.ops.atanh_custom(x)

    # 参考值：float32 精度下计算，再转回 float16
    ref = torch.atanh(x.float()).half()

    diff = (y.float() - ref.float()).abs().max().item()
    print(f"shape            : {list(x.shape)}")
    print(f"max |y - ref|    : {diff:.6f}")
    # float16 精度下与参考实现的容差
    assert diff < 1e-2, "result mismatch"
    print("PASS")


if __name__ == "__main__":
    run()

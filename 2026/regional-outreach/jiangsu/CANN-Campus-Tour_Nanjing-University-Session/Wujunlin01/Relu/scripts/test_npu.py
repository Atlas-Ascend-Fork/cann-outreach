#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子 NPU 端到端验证脚本（需要 CANN + torch_npu 环境，且算子已部署）

前置条件：
  1. 已执行 bash build.sh 编译成功；
  2. 已将构建产物部署到 CANN 算子目录（或导出 ASCEND_OPP_PATH），
     部署方式见 README「部署与调用（NPU）」一节；
  3. pip install torch torch_npu

用法：
  python3 scripts/test_npu.py            # 使用默认多组 4 维 shape
  python3 scripts/test_npu.py 2 4 6 8    # 自定义 shape [N4, N3, N2, N1]

说明：
  - fp16 下 relu 是精确选择运算，无舍入误差，故用 torch.equal 逐元素精确比较；
  - 不同 torch_npu 版本的 API 名略有差异（npu_set_device / npu.set_device、
    torch_npu.npu_relu），如调用报错请按本环境实际接口微调。
"""
import sys

import torch
import torch_npu


def run_case(shape):
    # 设置 NPU 设备（torch_npu 版本不同可能为 torch_npu.npu.set_device）
    torch_npu.npu_set_device("0")

    x = torch.randn(shape, dtype=torch.float16).npu()
    y = torch_npu.npu_relu(x)          # 部署后的 Relu 自定义算子
    golden = torch.relu(x.detach().cpu())

    out = y.cpu()
    assert out.dtype == torch.float16, f"dtype 不一致: {out.dtype}"
    assert out.shape == golden.shape, f"shape 不一致: {out.shape} vs {golden.shape}"
    assert torch.equal(out, golden), (
        f"数值不一致, max diff = {(out - golden).abs().max().item()}")
    print(f"[PASS] shape={list(shape)} dtype={out.dtype}")


def main():
    if len(sys.argv) == 5:
        shapes = [tuple(int(v) for v in sys.argv[1:5])]
    else:
        # 默认多组 4 维 shape，含不可被核数/tile 整除的非对齐 case
        shapes = [
            (2, 4, 8, 32),
            (1, 2, 3, 5),
            (3, 7, 11, 13),
            (2, 4, 5, 127),
        ]
    for shape in shapes:
        run_case(shape)
    print("NPU 端到端验证全部通过")


if __name__ == "__main__":
    main()

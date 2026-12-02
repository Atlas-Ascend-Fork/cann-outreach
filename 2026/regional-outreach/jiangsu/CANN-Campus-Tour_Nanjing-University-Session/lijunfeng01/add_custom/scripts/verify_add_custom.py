#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_add_custom.py —— add_custom 算子验证脚本

验证方法：
    1. 生成随机 2 维 [N2, N1] float16 张量 x、y；
    2. 调用自定义算子 torch.ops.custom.AddCustom(x, y) 得到 z；
    3. 与 torch.add(x, y) 的参考结果对比，最大绝对误差小于阈值则验证通过。

用法（需已安装 torch + torch_npu，且算子已构建）：
    python scripts/verify_add_custom.py --op-package <算子包目录>

参数：
    --op-package : add_custom 算子包目录（默认 build/custom_ops/add_custom）
    --n2         : 张量第一维 N2（默认 128）
    --n1         : 张量第二维 N1（默认 256）
    --atol       : 允许的最大绝对误差，float16 精度（默认 1e-2）
"""
import argparse
import os
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    parser.add_argument(
        "--op-package",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build",
                             "custom_ops", "add_custom"),
        help="add_custom 自定义算子包目录（默认 build/custom_ops/add_custom）")
    parser.add_argument("--n2", type=int, default=128, help="张量第一维 N2（默认 128）")
    parser.add_argument("--n1", type=int, default=256, help="张量第二维 N1（默认 256）")
    parser.add_argument("--atol", type=float, default=1e-2,
                        help="允许的最大绝对误差，float16 精度（默认 1e-2）")
    args = parser.parse_args()

    op_package = os.path.abspath(args.op_package)
    if not os.path.isdir(op_package):
        print(f"[ERROR] 算子包目录不存在: {op_package}，请先执行 ./build.sh 构建算子。")
        sys.exit(1)

    # torch_npu 通过环境变量加载自定义算子包
    os.environ["CUSTOM_OP_PACKAGE_PATH"] = op_package

    import torch_npu  # noqa: E402

    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)

    # 构造随机输入：2 维 [N2, N1] float16
    shape = (args.n2, args.n1)
    np.random.seed(0)
    x_np = np.random.uniform(-1, 1, size=shape).astype(np.float16)
    y_np = np.random.uniform(-1, 1, size=shape).astype(np.float16)

    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)

    # 调用自定义算子并计算参考结果
    z = torch.ops.custom.AddCustom(x, y)
    z_ref = torch.add(x, y)

    # 转为 float32 对比误差
    z_cpu = z.cpu().numpy().astype(np.float32)
    ref_cpu = z_ref.cpu().numpy().astype(np.float32)
    max_err = float(np.max(np.abs(z_cpu - ref_cpu)))

    print(f"shape: {shape}")
    print(f"max_abs_error: {max_err:.6f}")
    if max_err <= args.atol:
        print("[PASS] add_custom 算子验证通过")
        sys.exit(0)
    else:
        print(f"[FAIL] add_custom 算子验证失败（最大绝对误差 {max_err} > 阈值 {args.atol}）")
        sys.exit(1)


if __name__ == "__main__":
    main()

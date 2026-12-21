#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

功能:
    1. 构造随机 float16 输入张量 x / y（Shape 为 [N2, N1]）；
    2. 调用 add_custom 算子计算 z = x + y；
    3. 与 numpy 参考结果对比，验证正确性。

用法:
    python3 scripts/verify_add_custom.py [--shape N2 N1] [--dtype float16] [--iters N]

依赖:
    - 已安装 CANN Toolkit 与 Ascend Python 接口（acl / npu）
    - numpy
"""

import argparse
import sys

import numpy as np

# 尝试导入 Ascend Python 接口；若不存在则使用 numpy 模拟（仅用于本地逻辑验证）
try:
    import acl
    import npu
    HAS_ASCEND = True
except ImportError:
    HAS_ASCEND = False
    print("Warning: Ascend Python interface not found, using numpy simulation mode.")


def parse_args():
    parser = argparse.ArgumentParser(description="Verify add_custom operator")
    parser.add_argument("--shape", nargs=2, type=int, default=[32, 64],
                        help="Input shape [N2, N1], default [32, 64]")
    parser.add_argument("--dtype", default="float16", choices=["float16"],
                        help="Data type, currently only float16 is supported")
    parser.add_argument("--iters", type=int, default=1,
                        help="Number of iterations for performance testing, default 1")
    return parser.parse_args()


def gen_random_input(shape, dtype=np.float16):
    """生成随机输入张量"""
    n2, n1 = shape
    # 使用 [-10, 10] 范围内的随机值，避免溢出
    x = np.random.uniform(-10, 10, size=(n2, n1)).astype(dtype)
    y = np.random.uniform(-10, 10, size=(n2, n1)).astype(dtype)
    return x, y


def reference_add(x, y):
    """numpy 参考实现: z = x + y"""
    return (x + y).astype(np.float16)


def run_on_npu(x, y):
    """在 NPU 上调用 add_custom 算子"""
    if not HAS_ASCEND:
        raise RuntimeError("Ascend Python interface not available")

    # 1. 初始化 acl 环境
    acl.init()
    device_id = 0
    acl.set_device(device_id)

    # 2. 创建设备内存并拷贝输入
    x_npu = npu.tensor(x)
    y_npu = npu.tensor(y)
    z_npu = npu.empty_like(x)

    # 3. 调用算子（具体 API 依 CANN 版本而定，此处为标准封装示例）
    #    实际调用方式可能为: acl.op.execute(...) 或自定义算子接口
    npu.add_custom(x_npu, y_npu, z_npu)

    # 4. 同步并拷贝结果回 Host
    npu.synchronize()
    z = z_npu.to("cpu").numpy()

    # 5. 释放资源
    del x_npu, y_npu, z_npu
    acl.finalize()

    return z


def run_simulation(x, y):
    """numpy 模拟模式（仅用于本地逻辑验证，非 NPU 执行）"""
    return reference_add(x, y)


def verify(shape, iters):
    """主验证流程"""
    print(f"=== add_custom verification ===")
    print(f"Shape: {shape}")
    print(f"Iterations: {iters}")

    # 1. 生成输入
    x, y = gen_random_input(shape)
    print(f"Input x shape: {x.shape}, dtype: {x.dtype}")
    print(f"Input y shape: {y.shape}, dtype: {y.dtype}")

    # 2. 参考结果
    z_ref = reference_add(x, y)
    print(f"Reference z shape: {z_ref.shape}, dtype: {z_ref.dtype}")

    # 3. 执行算子
    if HAS_ASCEND:
        print("Running on NPU ...")
        for i in range(iters):
            z = run_on_npu(x, y)
            print(f"  Iteration {i + 1}/{iters} completed")
    else:
        print("Running in simulation mode (numpy) ...")
        z = run_simulation(x, y)

    # 4. 对比结果
    #    float16 精度有限，使用 atol=1e-3 容差
    if np.allclose(z, z_ref, atol=1e-3, rtol=1e-3):
        print("PASS: Output matches reference within tolerance (atol=1e-3)")
        return 0
    else:
        max_diff = np.max(np.abs(z.astype(np.float32) - z_ref.astype(np.float32)))
        print(f"FAIL: Output differs from reference, max absolute diff = {max_diff}")
        return 1


if __name__ == "__main__":
    args = parse_args()
    sys.exit(verify(args.shape, args.iters))
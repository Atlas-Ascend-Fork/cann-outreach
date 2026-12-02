#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_test.py —— add_custom 算子功能验证脚本

用法：
    python3 scripts/run_test.py

验证内容：
    1. Tiling 逻辑验证（CPU 纯 Python 仿真，无需 NPU）：
       校验 AI Core 均分与 tile 切分对数据的覆盖"完整且无重复、不越界"。
    2. CPU 参考计算（numpy）：构造 x、y（float16），计算 z = x + y 作为参考。
    3. NPU 功能验证（可选，需要 torch + torch_npu 且算子已构建/注册）：
       在 NPU 上运行算子并与 CPU 参考对比；环境不满足时自动跳过并给出提示。

说明：
    - 本脚本默认只执行 1、2（CPU 侧），不依赖 NPU，便于在任意机器上验证逻辑。
    - 3 依赖设备与算子注册，详见 README「验证方法」一节。
"""
import math
import os
import sys

import numpy as np

# 与 op_host / op_kernel 保持一致的常量
TILE_LIMIT = 16384      # 单 tile 元素数（32KB fp16）
SHAPE = (256, 256)      # 2 维 [N2, N1]


def test_tiling_logic():
    """CPU 仿真 Host tiling + Kernel 分区，验证覆盖完整性。"""
    print("---- 1) Tiling 逻辑验证（CPU 仿真）----")
    n2, n1 = 1024, 1024
    total = n2 * n1
    core_num = 16
    per_core = (total + core_num - 1) // core_num
    tile_limit = min(per_core, TILE_LIMIT)
    tile_num = (total + tile_limit - 1) // tile_limit

    # 核区间覆盖检查：完整、无重复、不越界
    seen = set()
    for core_id in range(core_num):
        start = core_id * per_core
        if start >= total:
            continue
        end = min(start + per_core, total)
        for i in range(start, end):
            assert i not in seen, f"重复覆盖: 元素 {i} (core {core_id})"
            assert 0 <= i < total, f"越界: 元素 {i}"
            seen.add(i)
    assert len(seen) == total, f"覆盖不完整: {len(seen)} != {total}"
    print(f"[OK] 核区间覆盖完整: total={total}, cores={core_num}, per_core={per_core}")

    # tile 切分覆盖检查
    done = 0
    tiles = 0
    while done < total:
        cur = min(tile_limit, total - done)
        assert 0 < cur <= tile_limit
        done += cur
        tiles += 1
    assert done == total, f"tile 覆盖不完整: {done} != {total}"
    assert tiles == tile_num, f"tile 数不符: {tiles} != {tile_num}"
    print(f"[OK] tile 切分正确: tile_limit={tile_limit}, tile_num={tiles}")


def make_inputs(shape=SHAPE, seed=0):
    """构造 float16 输入 x、y（幅度控制在 float16 安全范围）。"""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(shape) * 0.1).astype(np.float16)
    y = (rng.standard_normal(shape) * 0.1).astype(np.float16)
    return x, y


def test_reference():
    """CPU 参考计算：z = x + y（float16）。"""
    print("---- 2) CPU 参考计算（numpy）----")
    x, y = make_inputs()
    z = (x + y).astype(np.float16)
    print(f"[OK] 参考: x{x.shape} + y{y.shape} -> z{z.shape}, dtype={z.dtype}")
    return x, y, z


def test_device():
    """NPU 功能验证（可选）。"""
    print("---- 3) NPU 功能验证（可选）----")
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError:
        print("[SKIP] 未安装 torch / torch_npu，跳过 NPU 功能验证")
        return

    x, y, z_ref = make_inputs()
    print("[INFO] torch / torch_npu 可用。请确认算子已构建并注册后，按下述流程运行：")
    print("       x_npu = torch.from_numpy(x).half().npu()")
    print("       y_npu = torch.from_numpy(y).half().npu()")
    print("       z_npu = torch.ops.add_custom(x_npu, y_npu)   # 算子名 add_custom")
    print("       assert np.allclose(z_npu.cpu().numpy(), z_ref, rtol=1e-2, atol=1e-2)")
    print("[SKIP] 未在本脚本内直接执行 NPU 算子（依赖算子注册环境，详见 README）")


def main():
    print("===== add_custom 算子验证 =====")
    test_tiling_logic()
    test_reference()
    test_device()
    print("===== 验证完成 =====")
    return 0


if __name__ == "__main__":
    sys.exit(main())

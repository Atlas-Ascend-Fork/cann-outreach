#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

提供两类验证:
  1. tiling 逻辑验证 (纯 Python, 无需 NPU 硬件):
     复现 Host 侧 TilingAddCustom 的划分逻辑, 校验数据块是否完整覆盖
     全部元素且无重叠、无遗漏, 覆盖单块 / 整块 / 跨块 / 超大张量等场景。
  2. 功能验证 (可选, 需要 NPU 设备 + 已构建并加载的算子 + torch/torch_npu):
     调用 add_custom 算子, 与 PyTorch 参考实现 x + y 逐元素对比。

用法:
    python3 scripts/verify.py              # 执行全部验证 (环境缺失时自动跳过第 2 步)
    python3 scripts/verify.py --tiling     # 仅执行 tiling 逻辑验证
"""

import argparse
import sys

# 与 op_host/add_custom_tiling.cpp 中保持一致的块大小 (元素个数)
BLOCK_SIZE = 32768


# ----------------------------------------------------------------------------
# 1. tiling 逻辑验证
# ----------------------------------------------------------------------------
def verify_tiling(shape):
    """按 (n2, n1) 形状复现 tiling 划分, 校验覆盖完整性与无重叠。"""
    n2, n1 = shape
    total_dim_count = n2 * n1

    # 与 TilingAddCustom 保持一致的划分逻辑
    cur_block_dim_count = BLOCK_SIZE
    total_block_cnt = (total_dim_count + BLOCK_SIZE - 1) // BLOCK_SIZE
    cur_block_offset = 0

    visited = set()
    for i in range(total_block_cnt):
        start = cur_block_offset + i * cur_block_dim_count
        end = min(start + cur_block_dim_count, total_dim_count)  # 末块截断
        if start >= end:
            raise AssertionError(f"块 {i} 为空: start={start}, end={end}")
        for pos in range(start, end):
            if pos in visited:
                raise AssertionError(f"元素位置 {pos} 被重复处理")
            visited.add(pos)

    if len(visited) != total_dim_count:
        raise AssertionError(
            f"覆盖元素数 {len(visited)} != 总元素数 {total_dim_count}")

    print(f"  [OK] shape={shape}, 总元素数={total_dim_count}, "
          f"块大小={cur_block_dim_count}, 块数={total_block_cnt} 验证通过")


def run_tiling_verify():
    print("[1] tiling 逻辑验证 (无需硬件)")
    test_shapes = [
        (1, 1),          # 最小张量, 单块
        (2, 3),          # 非 2 的幂次
        (8, 256),        # 典型 2 维形状
        (1, BLOCK_SIZE), # 恰好整块
        (2, BLOCK_SIZE), # 恰好整块
        (3, BLOCK_SIZE + 1),  # 跨块, 末块 1 个元素
        (4, 70000),      # 多块 + 末块截断
        (1024, 1024),    # 较大张量
    ]
    for shape in test_shapes:
        verify_tiling(shape)
    print("  [PASS] 全部 shape 的 tiling 划分验证通过")


# ----------------------------------------------------------------------------
# 2. 功能验证 (可选)
# ----------------------------------------------------------------------------
def run_op_verify():
    print("[2] 算子功能验证 (需要 NPU 设备 + 已构建算子 + torch/torch_npu)")
    try:
        import torch
        import torch_npu  # noqa: F401
    except Exception as exc:  # 环境缺失时跳过
        print(f"  [SKIP] 当前环境不满足功能验证条件: {exc}")
        return

    n2, n1 = 8, 256
    device = "npu:0"
    torch_npu.npu_set_device(device)

    x = torch.randn(n2, n1, dtype=torch.float16, device=device)
    y = torch.randn(n2, n1, dtype=torch.float16, device=device)

    # 算子按 opdef 注册后, 可经 torch.ops 调用 (调用路径以实际注册为准)
    z = torch.ops.add_custom.add_custom(x, y)

    ref = (x + y).to(torch.float16)
    assert z.dtype == torch.float16, f"输出 dtype 应为 float16, 实际 {z.dtype}"
    assert z.shape == ref.shape, f"输出 shape 不匹配: {tuple(z.shape)} != {tuple(ref.shape)}"
    max_diff = (z.to(torch.float32) - ref.to(torch.float32)).abs().max().item()
    assert max_diff < 1e-2, f"结果不一致, 最大误差: {max_diff}"

    print(f"  [PASS] 功能验证通过: shape={tuple(z.shape)}, "
          f"dtype={z.dtype}, max_diff={max_diff:.2e}")


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    parser.add_argument("--tiling", action="store_true",
                        help="仅执行 tiling 逻辑验证")
    args = parser.parse_args()

    print("=" * 60)
    print("add_custom 算子验证 (z = x + y, float16, 2D ND)")
    print("=" * 60)
    run_tiling_verify()
    if not args.tiling:
        print("-" * 60)
        run_op_verify()
    print("=" * 60)
    print("验证完成")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子 —— 验证脚本
================================
用法:
    python3 scripts/test_add_custom.py              # 运行全部可运行的验证
    python3 scripts/test_add_custom.py --logic      # 仅运行纯逻辑自检（无需 NPU / CANN）
    python3 scripts/test_add_custom.py --npu        # 仅运行 NPU 端到端验证（需 CANN + 编译产物）

验证内容:
  1. 逻辑自检（纯 Python，无需 NPU / CANN）:
     - 校验 Tiling 切分算法（blockNum / blockDim / tailBlockDim），
       该算法必须与 op_host/src/add_custom.cpp 中 AddCustomImpl::Tiling 完全一致；
     - 校验逐元素加法 z = x + y 的 float16 参考结果。
  2. NPU 端到端（需要 CANN 环境 + 已构建并安装的 add_custom 算子）:
     在 ascend 设备上用 float16 [N2, N1] ND 张量运行 z = x + y，
     与 CPU 参考结果逐元素比较（float16 容差）。
"""
import argparse
import sys

# =============================================================================
# 1. 纯逻辑自检（无需 NPU / CANN，任何环境可运行）
# =============================================================================
def tiling_split(total: int, max_block_dim: int = 4096):
    """与 op_host/src/add_custom.cpp 中 AddCustomImpl::Tiling 的切分逻辑保持一致。

    返回 (block_num, block_dim, tail_block_dim)。
    """
    block_dim = min(max_block_dim, total)
    block_num = (total + block_dim - 1) // block_dim
    tail_block_dim = total - (block_num - 1) * block_dim
    return block_num, block_dim, tail_block_dim


def check_tiling():
    """校验 Tiling 切分算法：覆盖全部元素、无遗漏无重叠、参数合法。"""
    print("[逻辑自检] 校验 Tiling 切分算法 ...")
    cases = [
        (1, 1), (2, 3), (1, 128), (128, 1), (127, 1), (129, 1),
        (3, 100), (5, 1000), (128, 128), (1000, 7), (4096, 4096),
        (1, 4096), (2, 4096), (1024, 1024),
    ]
    for n2, n1 in cases:
        total = n2 * n1
        block_num, block_dim, tail = tiling_split(total)

        # 不变量 1：切分恰好覆盖 total 个元素（无遗漏、无重叠）
        covered = (block_num - 1) * block_dim + tail
        assert covered == total, f"切分覆盖错误: {n2}x{n1} covered={covered} != total={total}"

        # 不变量 2：参数合法
        assert block_num >= 1 and block_dim >= 1 and tail >= 1, f"参数非法: {n2}x{n1}"
        assert block_dim <= 4096, f"满块超过上限: {n2}x{n1} block_dim={block_dim}"
        assert tail <= block_dim, f"尾块大于满块: {n2}x{n1} tail={tail}"

        # 不变量 3：逐块还原应与 0..total 的连续编号一致（模拟逐元素处理不丢不重）
        rebuilt = []
        for bi in range(block_num):
            dim = block_dim if bi < block_num - 1 else tail
            start = bi * block_dim
            rebuilt.extend(range(start, start + dim))
        assert rebuilt == list(range(total)), f"逐块还原错误: {n2}x{n1}"
    print(f"[逻辑自检] Tiling 切分算法: PASS （共 {len(cases)} 组用例）")


def check_reference_add():
    """校验逐元素加法 z = x + y 的参考实现（float16）。"""
    print("[逻辑自检] 校验 float16 参考加法 z = x + y ...")
    try:
        import numpy as np
    except ImportError:
        # 无 numpy：退化为 float 加法语义校验
        x = [[1.0, -2.0, 0.5], [0.0, 4.5, -1.25]]
        y = [[2.0, 1.0, -0.25], [-0.5, 4.0, 0.125]]
        z = [[x[i][j] + y[i][j] for j in range(3)] for i in range(2)]
        expect = [[3.0, -1.0, 0.25], [-0.5, 8.5, -1.125]]
        assert z == expect, f"参考加法错误: {z}"
        print(f"[逻辑自检] 参考加法: PASS （无 numpy，float 语义; z={z}）")
        return

    x = np.array([[1.0, -2.0, 0.5, 3.0], [0.0, 4.5, -1.25, 2.75]], dtype=np.float16)
    y = np.array([[2.0, 1.0, -0.25, -3.0], [0.5, -4.0, 0.125, -2.5]], dtype=np.float16)
    z = (x + y).astype(np.float16)
    expect = x.astype(np.float32) + y.astype(np.float32)
    assert np.allclose(z.astype(np.float32), expect, rtol=1e-2, atol=1e-2), \
        f"float16 参考加法错误: z={z.tolist()}"
    print(f"[逻辑自检] 参考加法: PASS （float16; z={z.tolist()}）")


# =============================================================================
# 2. NPU 端到端验证（需要 CANN 环境 + 已构建并安装的 add_custom 算子）
# =============================================================================
def run_npu():
    """在 NPU 上运行 add_custom 并与 CPU 参考比较。返回 True/False/Skipped。"""
    try:
        import torch
        import torch_npu
    except ImportError as e:
        print(f"[NPU] 跳过：缺少 torch / torch_npu（{e}）。")
        print("      请先安装与 CANN 版本匹配的 torch_npu。")
        return "SKIP"

    # 加载自定义算子：假设已注册为 torch 自定义算子（不同集成方式下名字可能不同）。
    op = None
    try:
        op = torch.ops.npu.add_custom
    except Exception:
        op = None
    if op is None:
        op = getattr(getattr(torch_npu, "npu", None), "add_custom", None)
    if op is None:
        print("[NPU] 跳过：未找到已注册的 add_custom 算子。")
        print("      请先执行 ./build.sh 构建并安装算子，确认其在 torch_npu 中可用，")
        print("      并按实际注册名调整此处。")
        return "SKIP"

    torch.manual_seed(0)
    n2, n1 = 128, 256
    x = torch.randn(n2, n1, dtype=torch.float16).to("npu")
    y = torch.randn(n2, n1, dtype=torch.float16).to("npu")

    z = op(x, y)
    z_cpu = z.cpu().float()
    ref = (x.cpu().float() + y.cpu().float())
    ok = bool(torch.allclose(z_cpu, ref, rtol=1e-2, atol=1e-2))
    print(f"[NPU] z = x + y  shape={tuple(z.shape)}  dtype={z.dtype}  allclose={ok}")
    assert ok, "NPU 结果与 CPU 参考不一致"
    print("[NPU] PASS")
    return True


# =============================================================================
# main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--logic", action="store_true", help="仅运行纯逻辑自检（无需 NPU）")
    group.add_argument("--npu", action="store_true", help="仅运行 NPU 端到端验证")
    args = parser.parse_args()

    print("=" * 40)
    print("add_custom 算子验证")
    print("=" * 40)

    npu_result = None
    if not args.npu:
        check_tiling()
        check_reference_add()

    if not args.logic:
        npu_result = run_npu()

    print("\n" + "=" * 40)
    print("验证汇总")
    print("=" * 40)
    if not args.npu:
        print("纯逻辑自检   : PASS")
    if not args.logic:
        if npu_result is True:
            print("NPU 端到端   : PASS")
        elif npu_result == "SKIP":
            print("NPU 端到端   : SKIP（见上方提示，需 CANN + 已安装算子）")
        else:
            print("NPU 端到端   : FAIL")
            sys.exit(1)


if __name__ == "__main__":
    main()

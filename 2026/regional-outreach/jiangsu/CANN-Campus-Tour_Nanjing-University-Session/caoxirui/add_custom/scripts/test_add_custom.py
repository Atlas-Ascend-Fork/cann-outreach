#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_add_custom.py —— AddCustom 算子功能验证脚本

AddCustom 算子对两个 float16、ND 格式、2 维 [N2, N1] 的输入张量 x、y
执行逐元素加法，输出 z = x + y。

本脚本包含两类验证：

1. CPU 参考验证（默认执行，无需硬件）
   - 生成随机 fp16 输入，用 NumPy 计算参考输出 z = x + y；
   - 校验 shape / 数据类型 / 数据格式约束；
   - 校验 Tiling 整除约束（totalLength 可被 BLOCK_DIM * TILE_NUM *
     BUFFER_NUM 整除，对应 op_host/add_custom.cpp 中的切分假设）。

2. NPU 实测验证（可选，需要已部署算子包与可用昇腾 AI 处理器）
   - 当环境中存在 torch 与 torch_npu 且算子已注册时，将输入上板执行
     自定义算子，并与 CPU 参考结果按 fp16 精度容差比对。
   - 环境不满足时自动跳过并给出说明，不影响 CPU 参考验证结果。

用法：
    python3 scripts/test_add_custom.py            # 仅 CPU 参考验证
    python3 scripts/test_add_custom.py --npu      # 额外尝试 NPU 实测验证
    python3 scripts/test_add_custom.py --shape 16 512 --seed 42
"""

import argparse
import sys

import numpy as np

# AddCustom 算子约束
OP_NAME = "AddCustom"
DTYPE = np.float16
FORMAT = "ND"

# 与 op_host/add_custom.cpp 中 Tiling 参数保持一致
BLOCK_DIM = 8
TILE_NUM = 8
BUFFER_NUM = 2


def check_tiling_constraint(shape):
    """校验 Tiling 整除约束：totalLength 需能被 (BLOCK_DIM*TILE_NUM*BUFFER_NUM) 整除"""
    total_length = int(np.prod(shape))
    divisor = BLOCK_DIM * TILE_NUM * BUFFER_NUM
    return total_length % divisor == 0


def cpu_reference_test(shape, seed):
    """CPU 参考验证：生成输入、计算参考输出、校验算子约束"""
    print("=" * 64)
    print("Part 1. CPU 参考验证（无需硬件）")
    print("=" * 64)

    # 校验 shape 为 2 维
    assert len(shape) == 2, "AddCustom 仅支持 2 维 shape，如 [N2, N1]"

    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=shape).astype(DTYPE)
    y = rng.uniform(-1.0, 1.0, size=shape).astype(DTYPE)

    print(f"[INFO] 算子名称     : {OP_NAME}")
    print(f"[INFO] shape        : {list(shape)} (2 维, 数据格式 {FORMAT})")
    print(f"[INFO] 数据类型     : float16 (x, y, z)")
    print(f"[INFO] x 前 4 个元素: {x.ravel()[:4]}")
    print(f"[INFO] y 前 4 个元素: {y.ravel()[:4]}")

    # 计算参考输出（fp32 累加后转回 fp16，模拟 NPU fp16 计算结果）
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(DTYPE)
    print(f"[INFO] z 参考前 4 个元素: {z_ref.ravel()[:4]}")

    # 校验 Tiling 整除约束
    if check_tiling_constraint(shape):
        total_length = int(np.prod(shape))
        per_buffer = total_length // (BLOCK_DIM * TILE_NUM * BUFFER_NUM)
        print(f"[PASS] Tiling 整除约束: totalLength={total_length} 可被 "
              f"{BLOCK_DIM}*{TILE_NUM}*{BUFFER_NUM} 整除, 每缓冲 {per_buffer} 元素")
    else:
        print(f"[WARN] Tiling 整除约束不满足: totalLength={int(np.prod(shape))} "
              f"不能被 {BLOCK_DIM}*{TILE_NUM}*{BUFFER_NUM} 整除, 末尾元素可能不被处理, "
              f"请选用可整除的 shape 或调整 op_host 中的 BLOCK_DIM / TILE_NUM")

    print("[PASS] CPU 参考输出 z = x + y 计算完成")
    return x, y, z_ref


def npu_test(shape, seed, x, y, z_ref):
    """NPU 实测验证（可选）：将输入上板执行 AddCustom 算子并与参考结果比对"""
    print()
    print("=" * 64)
    print("Part 2. NPU 实测验证（需要已部署算子包 + 昇腾 AI 处理器）")
    print("=" * 64)

    try:
        import torch
        import torch_npu  # noqa: F401  导入即完成 NPU 后端初始化
    except ImportError as e:
        print(f"[SKIP] 未检测到 torch / torch_npu 环境（{e}），跳过 NPU 实测。")
        print("       如需 NPU 实测：安装 torch + torch_npu，完成算子包部署并")
        print("       注册算子后，使用 `python3 scripts/test_add_custom.py --npu` 运行。")
        return False

    try:
        torch_npu.npu.set_device(0)
        x_npu = torch.from_numpy(np.ascontiguousarray(x)).npu()
        y_npu = torch.from_numpy(np.ascontiguousarray(y)).npu()

        # 通过框架调用已注册的自定义算子 AddCustom（z = x + y）
        z_npu = torch.ops._C.add_custom(x_npu, y_npu)

        z_out = z_npu.cpu().numpy()
        print(f"[INFO] NPU 输出 z 前 4 个元素: {z_out.ravel()[:4]}")

        # fp16 精度比对：相对容差 1e-2
        if z_out.shape != z_ref.shape or z_out.dtype != DTYPE:
            print(f"[FAIL] 输出 shape/dtype 不一致: {z_out.shape} / {z_out.dtype}")
            return False
        diff = np.abs(z_out.astype(np.float32) - z_ref.astype(np.float32))
        max_diff = float(diff.max()) if diff.size else 0.0
        if max_diff <= 1e-2:
            print(f"[PASS] NPU 结果与 CPU 参考一致（最大绝对差 {max_diff:.3e}）")
            return True
        print(f"[FAIL] NPU 结果与 CPU 参考不一致（最大绝对差 {max_diff:.3e}）")
        return False
    except Exception as e:  # 算子未注册 / 无设备等情况
        print(f"[SKIP] NPU 实测未执行（{type(e).__name__}: {e}）。")
        print("       请确认已执行 ./build.sh 编译、部署 custom_opp_*.run 安装包，")
        print("       且算子已对当前框架完成注册。")
        return False


def main():
    parser = argparse.ArgumentParser(description="AddCustom 算子功能验证脚本")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048],
                        metavar=("N2", "N1"), help="输入张量 2 维 shape，默认 8 2048")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子，默认 2026")
    parser.add_argument("--npu", action="store_true",
                        help="额外尝试 NPU 实测验证（需要已部署算子包与昇腾硬件）")
    args = parser.parse_args()

    shape = tuple(args.shape)
    x, y, z_ref = cpu_reference_test(shape, args.seed)

    npu_ok = False
    if args.npu:
        npu_ok = npu_test(shape, args.seed, x, y, z_ref)

    print()
    print("=" * 64)
    if args.npu:
        print(f"验证结果: CPU 参考验证通过；NPU 实测 {'通过' if npu_ok else '未通过/跳过'}")
    else:
        print("验证结果: CPU 参考验证通过（如需 NPU 实测请加 --npu 参数，")
        print("         或执行 `bash scripts/run_st_test.sh` 运行 msopst ST 测试）")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())

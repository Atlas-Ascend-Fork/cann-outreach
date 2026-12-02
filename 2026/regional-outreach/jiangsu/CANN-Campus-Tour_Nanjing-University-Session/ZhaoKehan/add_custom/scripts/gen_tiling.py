#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_tiling.py — add_custom 算子 Tiling 参数生成与校验工具

功能：
  1. 按照 Host 侧 TilingFunc 相同的逻辑，根据输入 shape 计算 Tiling 参数；
  2. 按照 Kernel 侧相同的逻辑，模拟多核切分，校验每个核的起止偏移、
     32 字节对齐约束与元素总覆盖，输出 Tiling 参数（JSON）与切分明细。

本脚本不依赖任何第三方库，仅用于开发阶段的 Tiling 逻辑验证，
不会访问 NPU 设备。

用法：
  python3 gen_tiling.py --n2 8 --n1 4096 [--blocks 8]
  python3 gen_tiling.py --shape 8,4096
"""

import argparse
import json
import sys

# 以下常量需与 op_host/src/add_custom_tiling.cpp 和
# op_kernel/add_custom.cpp 中保持一致
ALIGN_ELEM = 16          # FP16 下 32 字节对齐 = 16 个元素
TILE_LENGTH = 16384      # 单核单次处理的数据块长度（元素个数）
NUM_BLOCKS_DEFAULT = 8   # 默认 SIMD 核数（Host 侧 NUM_BLOCKS）


def align_up(value, alignment):
    """向上对齐到 alignment 的整数倍"""
    return (value + alignment - 1) // alignment * alignment


def compute_tiling(n2, n1, num_blocks):
    """按照 Host 侧 TilingFunc 的逻辑计算 Tiling 参数"""
    total_length = n2 * n1
    return {
        "shape": [n2, n1],
        "totalLength": total_length,
        "numBlocks": num_blocks,
    }


def simulate_kernel(total_length, num_blocks):
    """
    按照 Kernel 侧相同的逻辑模拟多核切分

    返回 (ok, cores)：ok 表示校验是否通过，
    cores 为每个核的切分区间明细。
    """
    if total_length == 0:
        print("[ERROR] 输入张量元素个数不能为 0", file=sys.stderr)
        return False, []

    # 与 op_kernel/add_custom.cpp 中 Init() 相同的切分逻辑
    aligned_total = align_up(total_length, ALIGN_ELEM)
    core_cal_count = align_up((aligned_total + num_blocks - 1) // num_blocks,
                              ALIGN_ELEM)

    cores = []
    covered = 0
    ok = True
    for idx in range(num_blocks):
        core_offset = idx * core_cal_count
        cal_count = min(core_cal_count, total_length - core_offset) \
            if core_offset < total_length else 0
        offset_aligned = (core_offset * 2) % 32 == 0
        cores.append({
            "coreIdx": idx,
            "offset": core_offset,
            "calCount": cal_count,
            "end": core_offset + cal_count,
            "offsetAligned32B": offset_aligned,
        })
        covered += cal_count
        if not offset_aligned:
            ok = False
            print(f"[ERROR] core{idx} 起始偏移未满足 32B 对齐: "
                  f"{core_offset} 元素", file=sys.stderr)

    if covered != total_length:
        ok = False
        print(f"[ERROR] 元素覆盖不完整: covered={covered}, "
              f"total={total_length}", file=sys.stderr)
    return ok, cores


def main():
    parser = argparse.ArgumentParser(
        description="add_custom Tiling 参数生成与校验工具")
    parser.add_argument("--n2", type=int, help="输入张量维度 0 大小 (N2)")
    parser.add_argument("--n1", type=int, help="输入张量维度 1 大小 (N1)")
    parser.add_argument("--shape", type=str,
                        help="输入张量 shape，格式 N2,N1（与 --n2/--n1 二选一）")
    parser.add_argument("--blocks", type=int, default=NUM_BLOCKS_DEFAULT,
                        help=f"SIMD 核数（默认 {NUM_BLOCKS_DEFAULT}）")
    args = parser.parse_args()

    if args.shape:
        parts = [int(p) for p in args.shape.split(",")]
        if len(parts) != 2:
            print("[ERROR] --shape 格式应为 N2,N1", file=sys.stderr)
            sys.exit(1)
        n2, n1 = parts
    elif args.n2 is not None and args.n1 is not None:
        n2, n1 = args.n2, args.n1
    else:
        parser.error("请通过 --n2/--n1 或 --shape 指定输入张量 shape")

    tiling = compute_tiling(n2, n1, args.blocks)
    print("=== Tiling 参数 ===")
    print(json.dumps(tiling, ensure_ascii=False, indent=2))

    ok, cores = simulate_kernel(tiling["totalLength"], args.blocks)
    print("\n=== 多核切分明细 ===")
    print(f"{'core':>5} {'offset':>12} {'calCount':>10} "
          f"{'end':>12} {'32B对齐':>8}")
    for core in cores:
        align_str = "OK" if core["offsetAligned32B"] else "FAIL"
        print(f"{core['coreIdx']:>5} {core['offset']:>12} "
              f"{core['calCount']:>10} {core['end']:>12} {align_str:>8}")

    if ok:
        print("\n[PASS] Tiling 校验通过：元素覆盖完整，全部核偏移满足 32B 对齐")
    else:
        print("\n[FAIL] Tiling 校验失败", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

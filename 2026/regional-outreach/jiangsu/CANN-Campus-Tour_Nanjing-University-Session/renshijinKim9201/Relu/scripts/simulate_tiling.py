#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulate_tiling.py —— Relu 算子「分核 / 分块 / 搬运」策略离线校验

不依赖 NPU、不依赖 CANN，用 numpy 按 Host 侧 TilingFunc 与 Kernel 侧
CopyIn/Compute/CopyOut 完全相同的逻辑重放一遍，逐条校验题目要求：

  1. 4 维 ND shape 按连续展平成一维，总元素数 = prod(shape)
  2. 每核长度向上取整：blockLength = ceil(total / coreNum)
  3. 最后一个核只处理余量；(coreNum - 1) * blockLength < total，保证没有空核
  4. 各核区间互不重叠、并集恰为 [0, total)，不重复计算、不遗漏
  5. 每核 Double Buffer（BUFFER_NUM = 2）
  6. tileLength 由 UB 容量推算，且 2 * BUFFER_NUM * tileLength * 2B <= UB * 3/4
  7. 每个 tile 的搬迁长度 <= tileLength，尾块按实际长度搬运（DataCopyPad 语义），不越界

用法：
    python3 simulate_tiling.py                     # 跑一批典型 shape
    python3 simulate_tiling.py --shape 2,3,5,7     # 只跑指定 shape
    python3 simulate_tiling.py --ub 196608         # 指定 UB 容量（默认 192KB）
"""

import argparse
import sys

import numpy as np

# ---------------------------------------------------------------------------
# 与 op_host/relu_tiling.h 完全一致的常量（改一处必须同步另一处）
# ---------------------------------------------------------------------------
MAX_CORE_NUM = 8          # RELU_MAX_CORE_NUM
BUFFER_NUM = 2            # RELU_BUFFER_NUM（Double Buffer）
DTYPE_BYTES = 2           # RELU_DTYPE_BYTES（float16）
ALIGN_BYTES = 32          # RELU_UB_ALIGN_BYTES
ALIGN_NUM = ALIGN_BYTES // DTYPE_BYTES   # 16
BUDGET_NUM, BUDGET_DEN = 3, 4            # UB 最多使用 3/4
RESERVED_BYTES = 8 * 1024                # RELU_UB_RESERVED_BYTES
DEFAULT_UB_SIZE = 192 * 1024             # Ascend 910B 单核 UB


def parse_shape(text):
    """解析 '2,3,5,7' 或 '2x3x5x7'，要求 4 维。"""
    parts = [p for p in text.replace("x", ",").replace("*", ",").split(",") if p.strip()]
    dims = [int(p) for p in parts]
    if len(dims) != 4:
        raise ValueError("shape 必须是 4 维，例如 2,3,5,7")
    if any(d <= 0 for d in dims):
        raise ValueError("每个维度都必须大于 0")
    return dims


def calc_tile_length(ub_size, block_length):
    """对应 Host 侧 CalcTileLength：按 UB 容量（不超过 3/4）推算单 tile 元素数。"""
    budget = ub_size * BUDGET_NUM // BUDGET_DEN          # 硬约束：<= 3/4 UB
    usable = budget - RESERVED_BYTES if budget > RESERVED_BYTES else budget // 2
    per_buffer = usable // (2 * BUFFER_NUM)              # 输入 + 输出，各 Double Buffer
    per_buffer = per_buffer // ALIGN_BYTES * ALIGN_BYTES  # 32B 对齐
    tile = per_buffer // DTYPE_BYTES
    tile = max(tile, ALIGN_NUM)
    aligned_block = ((block_length + ALIGN_NUM - 1) // ALIGN_NUM) * ALIGN_NUM or ALIGN_NUM
    return min(tile, aligned_block)


def calc_tiling(shape, ub_size=DEFAULT_UB_SIZE):
    """对应 Host 侧 TilingFunc：返回 tiling 参数字典。"""
    total = int(np.prod(shape))
    if total == 0:
        return {"total": 0, "core_num": 1, "block": 1, "tile": ALIGN_NUM, "tile_num": 0}

    core_num = min(MAX_CORE_NUM, total) or 1     # 数据少时自动缩核
    block = -(-total // core_num)                # 向上取整
    real_core = -(-total // block)               # 反推实际核数，保证无空核
    tile = calc_tile_length(ub_size, block)
    tile_num = -(-block // tile)
    return {"total": total, "core_num": real_core, "block": block, "tile": tile, "tile_num": tile_num}


def core_range(tiling, core_idx):
    """对应 Kernel 侧 Init：返回本核的 [start, end)。"""
    total = tiling["total"]
    if total == 0:
        return 0, 0
    start = core_idx * tiling["block"]
    if start >= total:
        return start, start
    return start, min(start + tiling["block"], total)


def simulate(shape, ub_size=DEFAULT_UB_SIZE, seed=2024):
    """完整重放一遍 Host + Kernel 逻辑，逐条校验题目要求。"""
    tiling = calc_tiling(shape, ub_size)
    total = tiling["total"]
    block = tiling["block"]
    tile = tiling["tile"]
    core_num = tiling["core_num"]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    # ---- 1. 展平后总元素数 ----
    check("shape 展平", total == int(np.prod(shape)), "total=%d" % total)

    # ---- 2. 每核长度向上取整 ----
    expected_block = -(-total // min(MAX_CORE_NUM, total)) if total else 0
    check("每核长度向上取整", block == max(expected_block, 1), "blockLength=%d" % block)

    # ---- 3. 无空核 ----
    check("无空核", (core_num - 1) * block < total or total == 0,
          "(coreNum-1)*blockLength=%d < total=%d" % ((core_num - 1) * block, total))

    # ---- 4. 区间不重叠、无重复、全覆盖，最后一核为余量 ----
    ranges = [core_range(tiling, i) for i in range(core_num)]
    covered = 0
    overlap = False
    empty = False
    for idx, (start, end) in enumerate(ranges):
        if end <= start:
            empty = True
        if idx > 0 and start < ranges[idx - 1][1]:
            overlap = True
        covered += end - start
    check("区间无重叠", not overlap)
    check("无空核(实际区间)", not empty, "cores=%d" % core_num)
    check("全覆盖且无重复", covered == total, "sum(len)=%d == total=%d" % (covered, total))
    if core_num >= 1 and total > 0:
        check("最后一核处理余量",
              ranges[-1][1] == total and ranges[-1][1] - ranges[-1][0] <= block,
              "last core 长度=%d, blockLength=%d" % (ranges[-1][1] - ranges[-1][0], block))

    # ---- 5/6. Double Buffer + UB 3/4 约束 ----
    max_tile_bytes = 2 * BUFFER_NUM * tile * DTYPE_BYTES
    ub_budget = ub_size * BUDGET_NUM // BUDGET_DEN
    check("Double Buffer", BUFFER_NUM == 2, "BUFFER_NUM=%d" % BUFFER_NUM)
    check("UB 占用 <= 3/4", max_tile_bytes <= ub_budget,
          "%d B <= %d B (UB=%d)" % (max_tile_bytes, ub_budget, ub_size))

    # ---- 7. 逐 tile 搬运边界（DataCopyPad 语义） ----
    tile_ok = True
    tile_detail = ""
    for core_idx in range(core_num):
        start, end = ranges[core_idx]
        length = end - start
        if length == 0:
            continue
        loop = -(-length // tile)
        offset = 0
        for i in range(loop):
            count = min(tile, length - offset)
            if count <= 0 or count > tile:
                tile_ok = False
                tile_detail = "core=%d tile=%d count=%d" % (core_idx, i, count)
            offset += count
        if offset != length:
            tile_ok = False
            tile_detail = "core=%d 累计搬运 %d != %d" % (core_idx, offset, length)
    check("tile 搬运不越界", tile_ok, tile_detail)
    check("tileNum 足够", tiling["tile_num"] == 0 or tiling["tile_num"] >= -(-block // tile),
          "tileNum=%d" % tiling["tile_num"])

    # ---- 8. 数值重放：按核 + tile 分块计算，结果必须等于 numpy relu ----
    rng = np.random.RandomState(seed)
    x = rng.uniform(-8.0, 8.0, size=shape).astype(np.float16)
    golden = np.maximum(x, np.float16(0.0))
    actual = np.zeros(shape, dtype=np.float16)
    x_flat = x.reshape(-1)
    y_flat = actual.reshape(-1)
    for start, end in ranges:
        length = end - start
        offset = 0
        while offset < length:
            count = min(tile, length - offset)
            chunk = x_flat[start + offset:start + offset + count]
            y_flat[start + offset:start + offset + count] = np.maximum(chunk, np.float16(0.0))
            offset += count
    check("数值结果与 numpy.relu 一致", np.array_equal(actual, golden),
          "max|diff|=%s" % (np.max(np.abs(actual.astype(np.float32) - golden.astype(np.float32)))
                            if x.size else 0))

    return tiling, checks


CASES = [
    [1, 1, 1, 1],
    [1, 1, 1, 15],
    [1, 1, 1, 16],
    [1, 1, 1, 17],
    [2, 3, 5, 7],
    [1, 2, 3, 8],
    [4, 8, 16, 32],
    [1, 1, 100, 100],
    [3, 7, 11, 13],
    [2, 2, 2, 100003],
]


def print_case(shape, ub_size):
    tiling, checks = simulate(shape, ub_size)
    failed = [c for c in checks if not c[1]]
    status = "PASS" if not failed else "FAIL"
    print("[%s] shape=%-18s total=%-8d coreNum=%d blockLength=%-6d tileLength=%-7d tileNum=%d"
          % (status, str(shape), tiling["total"], tiling["core_num"], tiling["block"],
             tiling["tile"], tiling["tile_num"]))
    for name, ok, detail in checks:
        if not ok:
            print("       ✗ %s  %s" % (name, detail))
    return not failed


def main():
    parser = argparse.ArgumentParser(description="Relu 分核/分块策略离线校验")
    parser.add_argument("--shape", default=None, help="指定 4 维 shape，如 2,3,5,7")
    parser.add_argument("--ub", type=int, default=DEFAULT_UB_SIZE, help="UB 容量（Byte）")
    args = parser.parse_args()

    print("=" * 100)
    print("Relu 分核 / 分块策略校验（UB=%d B，Double Buffer，tile 不超过 UB 的 3/4）" % args.ub)
    print("=" * 100)

    if args.shape:
        cases = [parse_shape(args.shape)]
    else:
        cases = CASES

    all_ok = True
    for shape in cases:
        all_ok = print_case(shape, args.ub) and all_ok

    print("-" * 100)
    print("总计 %d 个 case，结果：%s" % (len(cases), "PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

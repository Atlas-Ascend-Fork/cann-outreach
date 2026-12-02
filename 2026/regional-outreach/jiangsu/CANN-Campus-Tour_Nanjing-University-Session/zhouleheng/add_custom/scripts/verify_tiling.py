#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验 add_custom 算子的 Tiling 切分逻辑。

本脚本按 op_host/add_custom.cpp 中 TilingFunc 的算法与 op_kernel/add_custom.cpp
中 Process 的循环方式做等价复算，因此无需 CANN 环境与昇腾设备即可运行，
用于在编译前后快速确认切分策略的正确性。

校验项:
    1. blockDim 落在 [1, coreNum] 内，且 blockDim * perCoreLength >= totalLength；
    2. perCoreLength、tileLength 均按 16 个 float16 元素（32B）对齐且非零；
    3. tileNum * tileLength >= perCoreLength；
    4. 按 Kernel 循环方式展开后，所有 AI Core 处理的数据区间互不重叠、
       无空洞，且覆盖的元素总数恰好等于 N2 * N1。

示例:
    python3 scripts/verify_tiling.py
    python3 scripts/verify_tiling.py --core-num 48 --ub-size 196608
"""

import argparse
import sys

ALIGN_NUM = 16     # float16：32B / 2B
BUFFER_NUM = 2     # 双缓冲
MAX_TILE_ELEM = 8192


def parse_args():
    parser = argparse.ArgumentParser(description="校验 add_custom 的 tiling 逻辑")
    parser.add_argument("--core-num", type=int, default=None,
                        help="仅测试指定核数（默认覆盖多组核数）")
    parser.add_argument("--ub-size", type=int, default=None,
                        help="仅测试指定 UB 字节数（默认覆盖多组取值）")
    return parser.parse_args()


def align_up(value, align):
    return (value + align - 1) // align * align


def align_down(value, align):
    return value // align * align


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def compute_tiling(total_length, core_num, ub_size):
    """与 TilingFunc 保持一致的 tiling 计算。"""
    if total_length == 0:
        return 1, 0, 0, 0

    aligned_blocks = ceil_div(total_length, ALIGN_NUM)
    block_num = min(aligned_blocks, core_num)
    block_dim = block_num

    per_core = align_up(ceil_div(total_length, block_num), ALIGN_NUM)

    tile_cap = MAX_TILE_ELEM
    if ub_size > 0:
        ub_cap = align_down(ub_size // (3 * BUFFER_NUM * 2), ALIGN_NUM)
        if 0 < ub_cap < tile_cap:
            tile_cap = ub_cap
    if tile_cap < ALIGN_NUM:
        tile_cap = ALIGN_NUM

    tile = min(per_core, tile_cap)
    tile = align_down(tile, ALIGN_NUM)
    if tile == 0:
        tile = ALIGN_NUM
    tile_num = ceil_div(per_core, tile)

    return block_dim, per_core, tile, tile_num


def kernel_spans(total_length, block_dim, per_core, tile_length, tile_num):
    """与 Kernel 侧 Init/Process 保持一致的区间展开。"""
    spans = []
    for block_idx in range(block_dim):
        start = block_idx * per_core
        if start >= total_length:
            continue
        block_length = min(per_core, total_length - start)
        offset = 0
        for _ in range(tile_num):
            if offset >= block_length:
                break
            length = min(tile_length, block_length - offset)
            if length <= 0:
                return None, "核 {} 出现非正的分块长度".format(block_idx)
            spans.append((start + offset, start + offset + length))
            offset += length
        if offset != block_length:
            return None, "核 {} 的循环未覆盖全部数据（{} != {}）".format(
                block_idx, offset, block_length)
    return spans, None


def check_one(n2, n1, core_num, ub_size):
    total_length = n2 * n1
    block_dim, per_core, tile_length, tile_num = compute_tiling(total_length, core_num, ub_size)
    errors = []

    if total_length == 0:
        if block_dim != 1:
            errors.append("空张量应只启动 1 个核")
        return errors

    if not (1 <= block_dim <= core_num):
        errors.append("blockDim {} 不在 [1, {}] 内".format(block_dim, core_num))
    if block_dim * per_core < total_length:
        errors.append("blockDim * perCoreLength = {} < totalLength = {}".format(
            block_dim * per_core, total_length))
    if per_core % ALIGN_NUM != 0:
        errors.append("perCoreLength {} 未按 {} 对齐".format(per_core, ALIGN_NUM))
    if tile_length <= 0 or tile_length % ALIGN_NUM != 0:
        errors.append("tileLength {} 非法（需为 {} 的正整数倍）".format(tile_length, ALIGN_NUM))
    if tile_num * tile_length < per_core:
        errors.append("tileNum * tileLength = {} < perCoreLength = {}".format(
            tile_num * tile_length, per_core))
    if tile_length > MAX_TILE_ELEM:
        errors.append("tileLength {} 超过上限 {}".format(tile_length, MAX_TILE_ELEM))

    spans, span_error = kernel_spans(total_length, block_dim, per_core, tile_length, tile_num)
    if span_error:
        errors.append(span_error)
        return errors

    covered = sum(end - begin for begin, end in spans)
    if covered != total_length:
        errors.append("覆盖元素数 {} != totalLength {}".format(covered, total_length))

    spans.sort()
    cursor = 0
    for begin, end in spans:
        if begin != cursor:
            errors.append("区间不连续：期望起点 {}，实际 {}".format(cursor, begin))
            break
        cursor = end
    if cursor != total_length:
        errors.append("区间终点 {} != totalLength {}".format(cursor, total_length))

    return errors


def main():
    args = parse_args()

    core_num_list = [args.core_num] if args.core_num else [1, 8, 20, 24, 32, 40, 48, 64]
    ub_size_list = [args.ub_size] if args.ub_size else [0, 192 * 1024, 256 * 1024, 512 * 1024]

    shapes = [
        (0, 0), (1, 1), (1, 15), (1, 16), (1, 17), (2, 3), (3, 5), (7, 13),
        (16, 16), (32, 1024), (64, 2048), (127, 255), (1, 4096), (4096, 1),
        (100, 1000), (1024, 1024), (7, 65537),
    ]

    total_cases = 0
    failed_cases = []
    for n2, n1 in shapes:
        for core_num in core_num_list:
            for ub_size in ub_size_list:
                total_cases += 1
                errors = check_one(n2, n1, core_num, ub_size)
                if errors:
                    failed_cases.append(((n2, n1, core_num, ub_size), errors))

    print("[verify_tiling] 共检查 {} 组（shape, 核数, UB 容量）组合".format(total_cases))
    if failed_cases:
        for key, errors in failed_cases[:10]:
            print("[verify_tiling] FAIL shape=[{}, {}] core_num={} ub_size={}".format(*key))
            for item in errors:
                print("    - {}".format(item))
        print("[verify_tiling] 结果: FAIL（{} 组失败）".format(len(failed_cases)))
        return 1

    print("[verify_tiling] 结果: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

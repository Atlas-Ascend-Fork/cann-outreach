#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""CPU-side reference check for gcd123.

This script does not need CANN or an NPU. It reproduces, in plain NumPy:
  1. the host-side broadcast/stride computation;
  2. the row/chunk split used by the kernel;
  3. the exact float32 vector-Euclid iteration implemented in op_kernel.

It then compares the simulated device result with the NumPy integer golden for
several 4D broadcast shapes (including 0/1/2048 and negative edge values).
This is evidence for the algorithm and index mapping only; it is not a claim
that the operator was compiled or executed on an NPU.
"""

import sys

import numpy as np

from golden import compute_golden


MAX_ITER = 32


def row_strides(shape):
    """Return (s4, s3, s2, s1) in output-coordinate space; 0 means broadcast."""
    n4, n3, n2, n1 = shape
    s4 = 0 if n4 == 1 else n3 * n2 * n1
    s3 = 0 if n3 == 1 else n2 * n1
    s2 = 0 if n2 == 1 else n1
    s1 = 0 if n1 == 1 else 1
    return s4, s3, s2, s1


def vector_gcd(a, b):
    """Mirror of the fixed-iteration float32 vector Euclid in the kernel."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    hi = np.maximum(a, b).astype(np.float32)
    lo = np.minimum(a, b).astype(np.float32)

    for _ in range(MAX_ITER):
        # done = 1 - min(lo, 1): 1 when lo == 0, else 0
        done = (np.float32(1.0) - np.minimum(lo, np.float32(1.0))).astype(np.float32)
        b_safe = (lo + done).astype(np.float32)
        q = np.floor((hi / b_safe).astype(np.float32)).astype(np.float32)
        r = (hi - q * lo).astype(np.float32)

        one_minus = (np.float32(1.0) - done).astype(np.float32)
        r = (r * one_minus).astype(np.float32)
        q_lo = (lo * one_minus).astype(np.float32)
        hi = (hi * done + q_lo).astype(np.float32)
        lo = r
    return hi


def simulate_kernel(self_arr, other_arr, cores=48):
    """Reproduce the kernel's multi-core row/chunk traversal and per-row load."""
    out_shape = tuple(max(a, b) for a, b in zip(self_arr.shape, other_arr.shape))
    out_n1, out_n2, out_n3, out_n4 = out_shape[3], out_shape[2], out_shape[1], out_shape[0]
    total_rows = out_n4 * out_n3 * out_n2

    self_flat = self_arr.reshape(-1).astype(np.float32)
    other_flat = other_arr.reshape(-1).astype(np.float32)
    out_flat = np.zeros(out_shape, dtype=np.float16).reshape(-1)
    written = np.zeros(total_rows, dtype=bool)

    s4, s3, s2, _ = row_strides(self_arr.shape)
    o4, o3, o2, _ = row_strides(other_arr.shape)

    # Same arithmetic as FillTiling in op_host/gcd123.asc.
    block_num = min(cores, total_rows)
    rows_per_core = (total_rows + block_num - 1) // block_num
    block_num = (total_rows + rows_per_core - 1) // rows_per_core
    tail_rows = total_rows - rows_per_core * (block_num - 1)

    tile = 4096
    for blk in range(block_num):
        start_row = blk * rows_per_core
        count_rows = tail_rows if blk == block_num - 1 else rows_per_core
        for row in range(start_row, start_row + count_rows):
            written[row] = True
            n2 = row % out_n2
            tmp = row // out_n2
            n3 = tmp % out_n3
            n4 = tmp // out_n3
            self_base = n4 * s4 + n3 * s3 + n2 * s2
            other_base = n4 * o4 + n3 * o3 + n2 * o2

            for start in range(0, out_n1, tile):
                count = min(tile, out_n1 - start)
                if self_arr.shape[3] == 1:
                    a = np.full(count, self_flat[self_base], dtype=np.float32)
                else:
                    a = self_flat[self_base + start:self_base + start + count]
                if other_arr.shape[3] == 1:
                    b = np.full(count, other_flat[other_base], dtype=np.float32)
                else:
                    b = other_flat[other_base + start:other_base + start + count]

                g = vector_gcd(np.abs(a), np.abs(b))
                out_flat[row * out_n1 + start:row * out_n1 + start + count] = g.astype(np.float16)

    assert written.all(), "multi-core row split left rows unwritten"
    return out_flat.reshape(out_shape), out_shape


def make_values(shape, seed, allow_negative=False):
    rng = np.random.default_rng(seed)
    count = int(np.prod(shape))
    values = rng.integers(0, 2049, size=count, dtype=np.int64)
    edge = [0, 1, 0, 2048, 12, 2047, 6]
    for i, value in enumerate(edge):
        if i < count:
            values[i] = value
    if allow_negative and count > 7:
        values[7] = -values[7]
    if count > 8:
        values[8] = values[0]
    return values.reshape(shape).astype(np.float16)


def check_row_split():
    """Check the host row-split arithmetic for many (totalRows, coreNum) pairs."""
    for total in range(1, 2000):
        for cores in (1, 2, 3, 7, 20, 40, 48, 64, 120):
            block_num = min(cores, total)
            rows_per_core = (total + block_num - 1) // block_num
            block_num = (total + rows_per_core - 1) // rows_per_core
            tail = total - rows_per_core * (block_num - 1)
            assert 1 <= block_num <= cores, (total, cores, block_num)
            assert 1 <= tail <= rows_per_core, (total, cores, tail, rows_per_core)
            assert rows_per_core * (block_num - 1) + tail == total
    print("[cpu_ref] PASS row split: totalRows 1..1999 x 9 core counts")


CASES = [
    ("same_shape", (2, 3, 4, 5), (2, 3, 4, 5), 201, False),
    ("scalar_rhs", (2, 3, 4, 5), (1, 1, 1, 1), 202, False),
    ("scalar_lhs", (1, 1, 1, 1), (4, 5, 6, 7), 203, False),
    ("row_broadcast", (2, 3, 4, 5), (1, 3, 1, 5), 204, False),
    ("col_broadcast", (2, 1, 4, 1), (1, 3, 1, 5), 205, False),
    ("big_broadcast", (4, 1, 16, 33), (1, 5, 1, 33), 206, False),
    ("negative_edge", (3, 1, 5, 2), (1, 7, 1, 2), 207, True),
]


def main():
    failures = 0
    check_row_split()
    for name, self_shape, other_shape, seed, negative in CASES:
        self_arr = make_values(self_shape, seed, negative)
        other_arr = make_values(other_shape, seed + 1, negative)
        golden = compute_golden(self_arr, other_arr)
        simulated, out_shape = simulate_kernel(self_arr, other_arr)
        ok = np.array_equal(simulated, golden)
        if not ok:
            mismatch = np.count_nonzero(simulated != golden)
            print("[cpu_ref] FAIL {} self={} other={} out={} mismatch={}".format(
                name, self_shape, other_shape, out_shape, mismatch))
            failures += 1
        else:
            print("[cpu_ref] PASS {} self={} other={} out={} elements={}".format(
                name, self_shape, other_shape, out_shape, golden.size))

    if failures:
        print("[cpu_ref] {} case(s) failed".format(failures))
        return 1
    print("[cpu_ref] all {} cases passed (algorithm + broadcast mapping)".format(len(CASES)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

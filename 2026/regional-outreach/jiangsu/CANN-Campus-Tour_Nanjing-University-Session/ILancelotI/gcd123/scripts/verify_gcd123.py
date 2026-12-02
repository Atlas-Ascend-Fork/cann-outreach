#!/usr/bin/env python3
"""Host-side verification for the gcd123 operator.

This script re-implements, in Python, the two decisions the C++ sources make:

  * tiling  -- op_host/gcd123.cpp: broadcast shape, the trailing contiguous run
               (`inner`), the outer block count, per-input strides and the UB
               chunk size;
  * kernel  -- op_kernel/gcd123.cpp: which input elements feed each output
               block, plus the branch-free fp32 Euclidean loop.

It then checks the assembled output against numpy.gcd on the broadcast operands
and asserts the invariants the kernel relies on. No NPU is required.

Usage:
    python3 scripts/verify_gcd123.py [--seed N]
"""

import argparse
import sys

import numpy as np

DIMS = 4
FLOAT_BUF_NUM = 6
UB_BYTES_PER_ELEM = 6 * 4 + 4 + 1 + 2 * 2  # must match kUbBytesPerElem in gcd123.cpp
UB_SIZE = 192 * 1024                       # Ascend 910B unified buffer per core
UB_BUDGET_CAP = 96 * 1024
MAX_CHUNK_ELEMS = 16384
MAX_EUCLID_ITERS = 32
CORE_NUM = 48  # the mirror only needs a plausible AIV count to check core arithmetic


def pad4(shape):
    """Right-align a shape onto 4 dims with leading ones (host: PadShape)."""
    if len(shape) > DIMS:
        raise ValueError(f"rank {len(shape)} > {DIMS} is rejected by the host")
    return (1,) * (DIMS - len(shape)) + tuple(int(d) for d in shape)


def compute_tiling(shape0, shape1):
    """Mirror of optiling::TilingFunc."""
    s0, s1 = pad4(shape0), pad4(shape1)
    out = []
    for d0, d1 in zip(s0, s1):
        if d0 != d1 and d0 != 1 and d1 != 1:
            raise ValueError(f"shapes {shape0} and {shape1} are not broadcastable")
        out.append(max(d0, d1))
    out = tuple(out)
    total = int(np.prod(out))

    runs, run_dims = [], []
    for shp in (s0, s1):
        run, n = 1, 0
        for k in range(DIMS - 1, -1, -1):
            if shp[k] != out[k]:
                break
            run *= out[k]
            n += 1
        runs.append(run)
        run_dims.append(n)

    inner = min(runs)
    covered = run_dims[0] if runs[0] <= runs[1] else run_dims[1]
    leading = DIMS - covered
    outer = total // inner

    strides = []
    for shp in (s0, s1):
        acc, st = 1, [0] * DIMS
        for k in range(DIMS - 1, -1, -1):
            st[k] = 0 if shp[k] == 1 else acc
            acc *= shp[k]
        strides.append(st)

    max_chunk = int(min(UB_SIZE // 2, UB_BUDGET_CAP) // UB_BYTES_PER_ELEM)
    max_chunk = min(max(max_chunk, 1), MAX_CHUNK_ELEMS)
    chunk = min(inner, max_chunk)
    segs_per_block = -(-inner // chunk)          # ceil, same as (inner + chunk - 1) / chunk
    total_segs = outer * segs_per_block
    block_dim = max(1, min(CORE_NUM, total_segs))
    seg_per_core = -(-total_segs // block_dim)

    return {
        "out_shape": out,
        "total": total,
        "inner": inner,
        "outer": outer,
        "leading": leading,
        "chunk": chunk,
        "segs_per_block": segs_per_block,
        "total_segs": total_segs,
        "block_dim": block_dim,
        "seg_per_core": seg_per_core,
        "stride0": strides[0],
        "stride1": strides[1],
    }


def src_offset(outer_idx, tiling, strides):
    """Mirror of Gcd123Kernel::SrcOffset."""
    idx, off = outer_idx, 0
    for k in range(tiling["leading"] - 1, -1, -1):
        dim = tiling["out_shape"][k]
        off += (idx % dim) * strides[k]
        idx //= dim
    return off


def kernel_euclid(a_int, b_int, iters=MAX_EUCLID_ITERS):
    """Mirror of Gcd123Kernel::Compute, in float32 like the vector units."""
    a = np.trunc(np.abs(np.asarray(a_int, dtype=np.float32)))   # Abs + CAST_TRUNC
    b = np.trunc(np.abs(np.asarray(b_int, dtype=np.float32)))
    for _ in range(iters):
        safe = np.maximum(b, np.float32(1.0))            # Maxs
        keep = b > np.float32(0.0)                       # CompareScalar
        q = np.floor(a / safe)                           # Div + CAST_FLOOR (+ cast back)
        rem = a - q * safe                               # Mul + Sub
        a, b = np.where(keep, b, a), np.where(keep, rem, b)  # two Selects
    return a.astype(np.int64)


def simulate(shape0, shape1, x, y):
    """Walk the kernel's segment loop and assemble the output tensor."""
    t = compute_tiling(shape0, shape1)
    xf, yf = np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
    out = np.zeros(t["total"], dtype=np.int64)
    for seg in range(t["total_segs"]):
        outer = seg // t["segs_per_block"]
        pos = (seg % t["segs_per_block"]) * t["chunk"]
        ln = min(t["chunk"], t["inner"] - pos)
        off0 = src_offset(outer, t, t["stride0"])
        off1 = src_offset(outer, t, t["stride1"])
        out[outer * t["inner"] + pos: outer * t["inner"] + pos + ln] = kernel_euclid(
            xf[off0 + pos: off0 + pos + ln], yf[off1 + pos: off1 + pos + ln]
        )
    return out.reshape(t["out_shape"]), t


def check_invariants(shape0, shape1, x, y):
    t = compute_tiling(shape0, shape1)
    problems = []
    if t["total"] % t["inner"] != 0:
        problems.append("inner does not divide total")
    leading_prod = int(np.prod(t["out_shape"][: t["leading"]]))
    if leading_prod != t["outer"]:
        problems.append(f"leading product {leading_prod} != outer {t['outer']}")
    if t["chunk"] < 1 or t["chunk"] > t["inner"]:
        problems.append("chunk outside [1, inner]")
    if t["total_segs"] != t["outer"] * t["segs_per_block"]:
        problems.append("totalSegs != outer * segsPerBlock")
    if t["block_dim"] * t["seg_per_core"] < t["total_segs"]:
        problems.append("core split does not cover every segment")
    for p, (strides, arr) in enumerate(((t["stride0"], x), (t["stride1"], y))):
        size = int(np.asarray(arr).size)
        for outer in range(t["outer"]):
            off = src_offset(outer, t, strides)
            if off + t["inner"] > size:
                problems.append(f"input {p} block {outer}: {off}+{t['inner']} > {size}")
                break
    return problems


def iter_count_needed(a_int, b_int):
    """How many loop passes are needed before every lane settles at b == 0."""
    a = np.abs(np.asarray(a_int, dtype=np.float32))
    b = np.abs(np.asarray(b_int, dtype=np.float32))
    for step in range(1, MAX_EUCLID_ITERS + 1):
        safe = np.maximum(b, np.float32(1.0))
        keep = b > np.float32(0.0)
        rem = a - np.floor(a / safe) * safe
        a, b = np.where(keep, b, a), np.where(keep, rem, b)
        if not np.any(b > np.float32(0.0)):
            return step
    return MAX_EUCLID_ITERS + 1


SHAPE_CASES = [
    ((2, 3, 4, 5), (2, 3, 4, 5)),
    ((2, 3, 4, 5), (1, 3, 1, 5)),
    ((2, 1, 1, 1), (1, 3, 4, 5)),
    ((1, 1, 1, 1), (2, 3, 4, 5)),
    ((4, 5), (5,)),                      # rank < 4, right-aligned broadcast
    ((7,), (7,)),
    ((2, 3, 4, 1), (2, 3, 1, 5)),        # last dim broadcast on both sides
    ((3, 1, 7, 9), (1, 5, 1, 9)),
    ((1, 1, 1, 1), (1, 1, 1, 1)),
]


def run(rng):
    failures = 0

    print("== broadcast mapping vs numpy.gcd ==")
    for shape0, shape1 in SHAPE_CASES:
        x = rng.integers(0, 2049, size=shape0)
        y = rng.integers(0, 2049, size=shape1)
        if x.size > 6:
            x.flat[rng.integers(0, x.size, 3)] = 0   # exercise gcd(x, 0) / gcd(0, 0)
        if y.size > 6:
            y.flat[rng.integers(0, y.size, 3)] = 0

        got, t = simulate(shape0, shape1, x, y)
        want = np.gcd(
            np.broadcast_to(x.astype(np.int64), t["out_shape"]),
            np.broadcast_to(y.astype(np.int64), t["out_shape"]),
        )
        ok = np.array_equal(got, want)
        problems = check_invariants(shape0, shape1, x, y)
        status = "PASS" if ok and not problems else "FAIL"
        failures += 0 if status == "PASS" else 1
        print(f"  [{status}] {shape0} x {shape1} -> {t['out_shape']} "
              f"(inner={t['inner']}, outer={t['outer']}, chunk={t['chunk']})")
        for p in problems:
            print(f"         invariant: {p}")

    print("== fp32 Euclidean loop vs numpy.gcd (all pairs 0..1024) ==")
    bad = 0
    for lo in range(0, 1025, 64):
        a = np.arange(lo, min(lo + 64, 1025), dtype=np.int64)[:, None]
        b = np.arange(0, 1025, dtype=np.int64)[None, :]
        aa, bb = np.broadcast_arrays(a, b)
        bad += int(np.count_nonzero(kernel_euclid(aa, bb) != np.gcd(aa, bb)))
    failures += 1 if bad else 0
    print(f"  [{'PASS' if not bad else 'FAIL'}] mismatches={bad}")

    print("== fp32 Euclidean loop on large fp16-representable integers ==")
    raw = np.minimum(rng.integers(0, 65505, size=200_000), 65504)
    vals = np.where(raw <= 2048, raw, np.float16(raw).astype(np.int64))  # half rounds >2048
    other = rng.permutation(vals)
    bad = int(np.count_nonzero(kernel_euclid(vals, other) != np.gcd(vals, other)))
    failures += 1 if bad else 0
    print(f"  [{'PASS' if not bad else 'FAIL'}] 200000 random pairs, mismatches={bad}")

    print("== iteration budget ==")
    fib = [1, 1]
    while fib[-1] + fib[-2] <= 65504:
        fib.append(fib[-1] + fib[-2])
    pairs_a = np.array(fib[:-1] + [65504, 65504, 0, 1] + list(rng.integers(0, 65505, 50_000)))
    pairs_b = np.array(fib[1:] + [65503, 65504, 1, 0] + list(rng.integers(0, 65505, 50_000)))
    pairs_b = np.where(pairs_b > 65504, np.float16(pairs_b).astype(np.int64), pairs_b)
    worst = iter_count_needed(pairs_a, pairs_b)
    ok = worst <= MAX_EUCLID_ITERS
    failures += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] worst case needs {worst} passes, "
          f"kernel runs {MAX_EUCLID_ITERS}")

    print("== negative / fractional fp16 inputs ==")
    x = rng.uniform(-50, 50, size=(3, 4, 5, 6)).astype(np.float16)
    y = rng.uniform(-30, 30, size=(3, 4, 5, 6)).astype(np.float16)
    got, t = simulate((3, 4, 5, 6), (3, 4, 5, 6), x, y)
    want = np.gcd(
        np.trunc(np.abs(x.astype(np.float32))).astype(np.int64),
        np.trunc(np.abs(y.astype(np.float32))).astype(np.int64),
    )
    ok = np.array_equal(got, want)
    failures += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] gcd(|trunc(x)|, |trunc(y)|)")

    print("== tiling edge cases ==")
    edge = [
        ((1, 1, 1, 1), (1, 1, 1, 1)),
        ((1, 64), (64, 1)),          # both operands broadcast on the inner dim
        ((16, 1024), (1024,)),
    ]
    for shape0, shape1 in edge:
        x = rng.integers(0, 100, size=shape0)
        y = rng.integers(1, 100, size=shape1)
        got, t = simulate(shape0, shape1, x, y)
        want = np.gcd(
            np.broadcast_to(x.astype(np.int64), t["out_shape"]),
            np.broadcast_to(y.astype(np.int64), t["out_shape"]),
        )
        ok = np.array_equal(got, want)
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {shape0} x {shape1}: "
              f"inner={t['inner']}, outer={t['outer']}, chunk={t['chunk']}")

    print()
    if failures:
        print(f"FAILED: {failures} check(s) did not pass")
        return 1
    print("All checks passed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    return run(np.random.default_rng(args.seed))


if __name__ == "__main__":
    sys.exit(main())

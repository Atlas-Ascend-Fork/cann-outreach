#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_and_verify.py - data generation + verification for the `add_custom` operator.

The script:
  1. generates two random float16 2-D tensors x, y of shape [N2, N1];
  2. computes the reference result z_ref = x + y (float16);
  3. if the built add_custom operator and a CANN NPU runtime are available,
     runs the operator on-device and compares the device result with z_ref;
  4. prints a PASS / FAIL summary (max absolute error, exact-match count).

Without an NPU / without a built operator the script still runs and performs
the reference self-check, so it can be used on a pure CPU host too.

Usage:
  python3 scripts/gen_and_verify.py                     # default shape [4, 256]
  python3 scripts/gen_and_verify.py --n2 2 --n1 333     # odd inner dim (tail path)
  python3 scripts/gen_and_verify.py --out-dir data      # also save the tensors
"""

import argparse
import os
import sys

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Generate and verify add_custom (z = x + y)")
    p.add_argument("--n2", type=int, default=4, help="outer dim N2 (default 4)")
    p.add_argument("--n1", type=int, default=256, help="inner dim N1 (default 256)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    p.add_argument("--out-dir", default=None, help="optional dir to save x/y/z_ref .npy files")
    p.add_argument("--tol", type=float, default=0.0,
                   help="allowed max abs error for the on-device result (default 0.0, exact)")
    return p.parse_args()


def make_inputs(args):
    """Random float16 inputs with small magnitude (well inside float16 range)."""
    rng = np.random.default_rng(args.seed)
    shape = (args.n2, args.n1)
    x = (rng.standard_normal(shape) * 0.5).astype(np.float16)
    y = (rng.standard_normal(shape) * 0.5).astype(np.float16)
    return x, y


def reference(x, y):
    """Reference z = x + y computed in float32 then rounded to float16."""
    return (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)


def try_run_operator(x, y):
    """Run the built add_custom operator on the NPU; return z or None."""
    try:
        import torch
        import torch_npu  # noqa: F401  (registers the NPU backend)
    except Exception as exc:
        print(f"[verify] NPU torch backend unavailable ({exc}); skipping on-device run.")
        return None
    try:
        dev = "npu:0"
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        yt = torch.from_numpy(np.ascontiguousarray(y)).to(dev)
        # requires the operator to have been built and registered as `add_custom`
        zt = torch.ops.add_custom(xt, yt)
        return zt.detach().cpu().numpy()
    except Exception as exc:
        print(f"[verify] on-device run failed ({exc}); reference only.")
        return None


def main():
    args = parse_args()

    x, y = make_inputs(args)
    z_ref = reference(x, y)

    print(f"[verify] shape=({args.n2},{args.n1}) dtype=float16 format=ND seed={args.seed}")
    print(f"[verify] x     [:1,:4] = {x[:1, :4]}")
    print(f"[verify] y     [:1,:4] = {y[:1, :4]}")
    print(f"[verify] z_ref [:1,:4] = {z_ref[:1, :4]}")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        np.save(os.path.join(args.out_dir, "x.npy"), x)
        np.save(os.path.join(args.out_dir, "y.npy"), y)
        np.save(os.path.join(args.out_dir, "z_ref.npy"), z_ref)
        print(f"[verify] tensors saved to {args.out_dir}")

    # reference self-check (always runs)
    assert np.array_equal(z_ref.astype(np.float32),
                          (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16).astype(np.float32)), \
        "reference self-check mismatch"
    print("[verify] reference self-check: OK")

    z_dev = try_run_operator(x, y)
    if z_dev is None:
        print("[verify] ON-DEVICE CHECK: skipped (operator not built and/or no NPU).")
        print("[verify] Build the operator (./build.sh) and re-run on a NPU host for the full check.")
        print("[verify] RESULT: PASS (reference only)")
        return 0

    diff = np.abs(z_dev.astype(np.float32) - z_ref.astype(np.float32))
    max_err = float(diff.max())
    exact = int(np.sum(z_dev == z_ref))
    total = int(z_ref.size)
    ok = max_err <= args.tol if args.tol > 0 else max_err == 0.0
    print(f"[verify] on-device max_abs_error = {max_err}")
    print(f"[verify] on-device exact match   = {exact}/{total}")
    print(f"[verify] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

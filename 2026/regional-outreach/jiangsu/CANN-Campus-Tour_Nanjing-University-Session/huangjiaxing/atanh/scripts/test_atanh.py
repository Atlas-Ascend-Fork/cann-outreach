#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_atanh.py
=============
Verification script for the atanh (element-wise hyperbolic arctangent)
AscendC operator.

What it does
------------
1. Builds a set of 4-D float16 test cases whose values lie in the valid domain
   |x| < 1.
2. Computes the reference result with NumPy (np.arctanh).
3. Invokes the operator (assumed built and registered) and compares the device
   output against the reference.

Prerequisites
-------------
* The operator is built (run ../build.sh) and available to the CANN runtime.
* torch / torch_npu (Ascend PyTorch adapter) and numpy are installed.

Usage
-----
    python scripts/test_atanh.py

The operator is invoked through `call_atanh` below. Depending on how the
operator is exposed (a registered torch op, a GE graph, or the ACL C API),
adjust that single function; the rest of the script is independent of the
integration path.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Reference implementation (host, NumPy).
# ---------------------------------------------------------------------------
def ref_atanh(x: np.ndarray) -> np.ndarray:
    """Element-wise atanh; defined for |x| < 1. Returns float16.

    Computed in float64 for accuracy, then cast to float16 to match the
    operator's output type.
    """
    return np.arctanh(np.asarray(x, dtype=np.float64)).astype(np.float16)


# ---------------------------------------------------------------------------
# Operator invocation (integration point).
# ---------------------------------------------------------------------------
def call_atanh(self_np: np.ndarray) -> np.ndarray:
    """
    Invoke the built atanh operator and return the result as a CPU float16
    NumPy array with the same shape as the input.

    This is the ONLY function you need to adapt to your integration path.
    The example below assumes the operator is registered with torch_npu as a
    torch op under the namespace `ascend` (adjust the namespace to match how
    the operator is exposed).
    """
    import torch
    import torch_npu  # noqa: F401  (initializes the NPU backend)

    self_t = torch.from_numpy(np.ascontiguousarray(self_np)).to(torch.float16)
    out_npu = torch.ops.ascend.atanh(self_t.npu())
    return out_npu.cpu().numpy()


# ---------------------------------------------------------------------------
# Test cases.
# ---------------------------------------------------------------------------
def build_cases():
    """4-D float16 cases whose values lie in the valid domain |x| < 1."""
    cases = []

    # A 4-D tensor spanning a range of values in (-1, 1).
    base = np.array([-0.9, -0.5, -0.1, -0.0, 0.0, 0.1, 0.5, 0.9, 0.99],
                    dtype=np.float16)
    x1 = base.reshape(1, 1, 1, 9).repeat(2, axis=0).repeat(3, axis=1).repeat(2, axis=2)
    cases.append(("4D values in (-1,1)", x1))  # shape [2, 3, 2, 9]

    # All zeros (atanh(0) == 0).
    x2 = np.zeros((2, 2, 2, 2), dtype=np.float16)
    cases.append(("all zeros", x2))

    # A small 4-D tensor with positive and negative values.
    x3 = np.array([[[[0.25, -0.25, 0.75, -0.75]]]], dtype=np.float16)
    cases.append(("small 4D", x3))  # shape [1, 1, 1, 4]

    # Values close to the domain boundary (still strictly inside |x| < 1).
    x4 = np.array([[[[0.999, -0.999, 0.99, -0.99]]]], dtype=np.float16)
    cases.append(("near boundary", x4))

    return cases


# ---------------------------------------------------------------------------
# Runner.
# ---------------------------------------------------------------------------
def main():
    cases = build_cases()
    total, passed = 0, 0
    for name, x in cases:
        total += 1
        expected = ref_atanh(x)
        actual = call_atanh(x)
        ok = (actual.shape == expected.shape) and np.allclose(
            actual, expected, rtol=1e-2, atol=1e-2)
        if ok:
            passed += 1
            print(f"[PASS] {name}: out shape {actual.shape}")
        else:
            print(f"[FAIL] {name}:")
            print(f"       expected {expected.ravel()[:8].tolist()} ...")
            print(f"       actual   {actual.ravel()[:8].tolist()} ...")
    print(f"\n{passed}/{total} cases passed.")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

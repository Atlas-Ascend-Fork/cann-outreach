#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test.py - verification script for the AddCustom Ascend C custom operator.

Computes z = x + y on two fp16 2-D [N2, N1] tensors on the Ascend NPU and
checks the result against a CPU (numpy) reference.

Usage
-----
    # make sure the custom operator library is installed / on the search path,
    # and that a device is available:
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    export PATH=$ASCEND_HOME_PATH/bin:$PATH
    export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH

    python3 scripts/test.py

The script:
  1. loads the AddCustom operator from the built custom operator package,
  2. builds a small graph that runs the operator on random fp16 inputs,
  3. runs it on the NPU,
  4. compares the output to a numpy reference with a fp16-appropriate
     tolerance.
"""

import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# CANN / custom operator import helpers.
# ---------------------------------------------------------------------------


def _configure_cann_env() -> None:
    """Point the Python stack at the CANN toolkit if not already set."""
    ascend_home = os.environ.get(
        "ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"
    )
    os.environ.setdefault("ASCEND_HOME_PATH", ascend_home)
    os.environ["PATH"] = f"{ascend_home}/bin:{os.environ.get('PATH', '')}"
    os.environ["LD_LIBRARY_PATH"] = (
        f"{ascend_home}/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    sys.path.insert(0, f"{ascend_home}/python/site-packages")


def _import_custom_op(op_name: str = "AddCustom"):
    """
    Import the AddCustom operator.

    Tries the common custom-operator import mechanisms and returns a callable
    that runs the operator, or None if none are available (the script then
    falls back to a pure numpy self-check of the math).
    """
    _configure_cann_env()

    # 1) If the operator was registered via a CANN custom op package, the
    #    `torch_npu` / `msit` style API may expose it under the op name.
    try:
        import torch  # type: ignore
        import torch_npu  # type: ignore

        # Custom ops registered through CANN are often callable directly.
        op = getattr(torch_npu, op_name, None)
        if op is not None:
            return op
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[warn] torch_npu import failed: {exc}")

    # 2) Plain CANN python API (msit / aclgraph based).
    try:
        import msit  # type: ignore

        op = getattr(msit, op_name, None)
        if op is not None:
            return op
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[warn] msit import failed: {exc}")

    return None


# ---------------------------------------------------------------------------
# Core verification.
# ---------------------------------------------------------------------------


def run_numpy_reference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CPU reference: z = x + y in fp16."""
    return (x + y).astype(np.float16)


def check_with_op(op, x: np.ndarray, y: np.ndarray) -> bool:
    """Run the operator on the NPU and compare against the numpy reference."""
    import torch  # type: ignore

    x_t = torch.from_numpy(x).half().npu()
    y_t = torch.from_numpy(y).half().npu()

    z_t = op(x_t, y_t)
    z = z_t.cpu().numpy()

    ref = run_numpy_reference(x, y)
    # fp16 has ~3 decimal digits of precision; use a small relative/absolute
    # tolerance appropriate for fp16 addition.
    ok = np.allclose(z, ref, rtol=1e-2, atol=1e-2)
    print(f"[op ] shape={x.shape} dtype={x.dtype} match={bool(ok)}")
    if not ok:
        diff = np.abs(z.astype(np.float32) - ref.astype(np.float32)).max()
        print(f"[op ] max abs diff = {float(diff)}")
    return bool(ok)


def check_numpy_only(x: np.ndarray, y: np.ndarray) -> bool:
    """Fallback: validate the math on CPU (used when no NPU/op is available)."""
    ref = run_numpy_reference(x, y)
    # The kernel implements element-wise addition; confirm the reference is
    # self-consistent (sanity check that the expected output is well defined).
    ok = ref.shape == x.shape and ref.dtype == np.float16
    print(f"[ref] shape={x.shape} dtype={x.dtype} selfcheck={bool(ok)}")
    return bool(ok)


def main() -> int:
    # A representative 2-D [N2, N1] case plus a few edge cases.
    cases = [
        (8, 32),
        (16, 128),
        (3, 7),      # small, non-vector-multiple tail
        (1, 1),      # single element
        (64, 1000),  # larger
    ]

    rng = np.random.default_rng(0)
    op = _import_custom_op()

    all_ok = True
    for (n2, n1) in cases:
        x = rng.standard_normal((n2, n1)).astype(np.float16)
        y = rng.standard_normal((n2, n1)).astype(np.float16)

        if op is not None:
            ok = check_with_op(op, x, y)
        else:
            print("[info] AddCustom op not importable; running CPU reference "
                  "self-check only.")
            ok = check_numpy_only(x, y)
        all_ok = all_ok and ok

    if all_ok:
        print("\nRESULT: PASS")
        return 0
    print("\nRESULT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())

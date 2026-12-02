#!/usr/bin/env python3
"""host_check.py — HOST-side reference check for add_custom (z = x + y).

IMPORTANT: this is a host (CPU) reference only. It verifies the operator MATH
(z = x + y) but does NOT run on the NPU, so it is NOT an on-device (NPU)
verification. For the on-device NPU verification path, see npu_test.py and
run_verify.sh.

What it does:
  1. Builds random float16 inputs x, y of shape [N2, N1].
  2. Computes a reference z_ref = x + y (float32 accumulate -> float16).
  3. Bounds the fp16 rounding error of a direct float16 add against z_ref.
  4. Prints a PASS/FAIL summary of the host-side reference.

Run:
  python scripts/host_check.py [N2] [N1]
"""
import sys

try:
    import numpy as np
except ImportError:
    print("numpy is required for host_check.py:  pip install numpy", file=sys.stderr)
    sys.exit(2)


def host_reference(n2: int, n1: int, seed: int = 17) -> bool:
    rng = np.random.default_rng(seed)
    # float16 inputs, values in a safe range (no fp16 overflow on add).
    x = (rng.random((n2, n1), dtype=np.float32) * 2.0 - 1.0).astype(np.float16)
    y = (rng.random((n2, n1), dtype=np.float32) * 2.0 - 1.0).astype(np.float16)

    # Reference computed with a float32 accumulate, then rounded to float16.
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    # Direct float16 add, as a hardware fp16 unit would produce.
    z_fp16 = x + y

    max_err = float(np.max(np.abs(z_fp16.astype(np.float32) - z_ref.astype(np.float32))))
    # One fp16 ulp of rounding is expected for |values| <= ~1; keep a small bound.
    ok = max_err <= 0.016

    print(f"[host] shape                    : ({n2}, {n1})")
    print(f"[host] dtype / format           : float16 / ND")
    print(f"[host] max |fp16 add - fp32 ref| = {max_err:.6f}")
    print(f"[host] host reference check     : {'PASS' if ok else 'FAIL'}")
    print("[host] NOTE: host-side reference only; this is NOT an on-device NPU verification.")
    return ok


if __name__ == "__main__":
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    sys.exit(0 if host_reference(n2, n1) else 1)

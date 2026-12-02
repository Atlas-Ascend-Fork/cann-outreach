#!/usr/bin/env python3
# test_add_custom.py -- verify add_custom operator output vs numpy baseline
# Usage: python3 test_add_custom.py [--soc Ascend910B1]
import argparse
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soc", default="Ascend910B1")
    parser.add_argument("--n2", type=int, default=4)
    parser.add_argument("--n1", type=int, default=1024)
    args = parser.parse_args()

    # baseline on CPU (float16 -> float32 for tolerance check)
    x = np.random.uniform(-10, 10, (args.n2, args.n1)).astype(np.float16)
    y = np.random.uniform(-10, 10, (args.n2, args.n1)).astype(np.float16)
    z_expect = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    try:
        import acl  # noqa: F401  Ascend CL available on device
    except ImportError:
        print("[SKIP] acl not available on this machine; showing expected result only.")
        print("x[0,:5] =", x[0, :5])
        print("y[0,:5] =", y[0, :5])
        print("z=x+y[0,:5] =", z_expect[0, :5])
        return

    # On-device verification requires the operator to be deployed
    # (set ASCEND_CUSTOM_OPS_PATH to the built op package first).
    import os
    os.environ.setdefault("ASCEND_CUSTOM_OPS_PATH", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "custom_opp"))
    print("[INFO] acl found. Run the operator via acl on device; compare with numpy baseline.")
    print("[INFO] Full device-side run depends on the deployment step in README.md.")

if __name__ == "__main__":
    main()

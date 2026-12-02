#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# add_custom operator - verification script.
#
# Runs the built add_custom operator on two float16, 2-D [N2, N1] ND tensors
# and checks the result against a NumPy reference (z = x + y).
#
# Prerequisites:
#   1. Build the operator:   ./build.sh
#   2. Load the CANN env:     source $ASCEND_HOME_HOME/set_env.bash
#   3. The acl / aclnn python modules are importable (they ship with CANN and
#      the built opapi).
#
# Usage (from the project root):
#   python3 scripts/op_test.py
#   python3 scripts/op_test.py --shape 1024,256 --seed 42
#
# NOTE: The exact aclnn binding names depend on the CANN release; align the
# call in run_add_custom() with the aclnn python interface of your CANN.
# ---------------------------------------------------------------------------
import argparse
import sys

import numpy as np


def make_inputs(shape, seed):
    """Create two random float16 input tensors."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape).astype(np.float16)
    y = rng.standard_normal(shape).astype(np.float16)
    return x, y


def reference_add(x, y):
    """NumPy reference: accumulate in float32, then cast back to float16."""
    return (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)


def run_add_custom(x, y):
    """Run the built add_custom operator and return the output as a numpy array.

    Uses the aclnn python interface exposed by the built opapi.
    """
    import acl
    import aclnn

    # 1. Initialise the runtime and bind a device.
    acl.init()
    device_id = 0
    acl.rt_set_device(device_id)

    # 2. Allocate device buffers and copy the inputs in.
    shape = x.shape
    nbytes = x.nbytes
    stream = acl.rt.create_stream()

    x_dev, x_size, _ = acl.rt.malloc(nbytes)
    y_dev, y_size, _ = acl.rt.malloc(nbytes)
    z_dev, z_size, _ = acl.rt.malloc(nbytes)
    acl.rt.copy_h2d(x_dev, x.ctypes.data, nbytes, stream)
    acl.rt.copy_h2d(y_dev, y.ctypes.data, nbytes, stream)

    # 3. Query the workspace size required by the operator.
    workspace_size, _ = aclnn.add_custom_get_workspace_size(x_dev, y_dev)
    workspace, _ = acl.rt.malloc(workspace_size if workspace_size > 0 else 1)

    # 4. Execute the operator.
    aclnn.add_custom(x_dev, y_dev, z_dev, workspace, stream)
    acl.rt.synchronize_stream(stream)

    # 5. Copy the result back to the host.
    z_host = np.empty(shape, dtype=np.float16)
    acl.rt.copy_d2h(z_host.ctypes.data, z_dev, nbytes, stream)

    # 6. Release device resources.
    for buf in (x_dev, y_dev, z_dev, workspace):
        acl.rt.free(buf)
    acl.rt.destroy_stream(stream)

    return z_host


def check_close(z, ref, name, rtol, atol):
    """Element-wise comparison against the reference with a tolerance."""
    z32 = z.astype(np.float32)
    r32 = ref.astype(np.float32)
    diff = np.abs(z32 - r32)
    tol = atol + rtol * np.abs(r32)
    if np.all(diff <= tol):
        print(f"[PASS] {name}: max diff = {diff.max():.4e}")
        return True
    print(f"[FAIL] {name}: max diff = {diff.max():.4e} (tol = {tol.max():.4e})")
    return False


def main():
    parser = argparse.ArgumentParser(description="add_custom verification")
    parser.add_argument("--shape", type=str, default="1024,256",
                        help="tensor shape as N2,N1 (default 1024,256)")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--rtol", type=float, default=1e-2, help="relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-2, help="absolute tolerance")
    args = parser.parse_args()

    shape = tuple(int(v) for v in args.shape.split(","))
    if len(shape) != 2:
        print("ERROR: --shape must be two dimensions, e.g. 1024,256")
        sys.exit(1)

    x, y = make_inputs(shape, args.seed)
    ref = reference_add(x, y)

    try:
        z = run_add_custom(x, y)
    except Exception as exc:  # noqa: BLE001 - report any runtime failure clearly
        print(f"[FAIL] operator execution raised: {exc!r}")
        print("Make sure the operator is built and the CANN env is loaded.")
        sys.exit(1)

    ok = check_close(z, ref, f"add_custom {shape} float16", args.rtol, args.atol)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

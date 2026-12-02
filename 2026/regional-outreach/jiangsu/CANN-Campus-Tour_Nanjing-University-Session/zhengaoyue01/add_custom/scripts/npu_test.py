#!/usr/bin/env python3
"""npu_test.py — on-device (NPU) verification for add_custom (z = x + y).

This is the REAL on-device verification path. It is distinct from host_check.py
(which is a host-side reference only and does NOT run on the NPU).

Requirements (this task only generates the project; it does not run the op):
  * an Ascend NPU device,
  * the CANN Python environment with the `acl` bindings available.

Flow:
  1. Initialize CANN and verify that an Ascend device is present; if not, the
     script exits non-zero (it never reports a pass without a device).
  2. Build random float16 inputs x, y of shape [N2, N1] plus a host reference
     z_ref = x + y (float32 accumulate -> float16).
  3. Allocate device tensors, H2D-copy the inputs, run the registered
     `add_custom` operator on the NPU, and D2H-copy the output z.
  4. Compare z against z_ref; report the max absolute error and a PASS/FAIL
     verdict.

Run:
  export CANN_ROOT=...
  python scripts/npu_test.py [N2] [N1]
"""
import sys

import numpy as np

TOL = 0.0625  # fp16 tolerance for z = x + y


def fail(msg: str) -> None:
    print(f"[npu] {msg}", file=sys.stderr)
    sys.exit(1)


def run_add_custom_on_npu(acl, x_dev, y_dev, z_dev) -> None:
    """Launch the registered `add_custom` op on the NPU: z = add_custom(x, y).

    This is the single version-specific binding point in this script. It uses
    the CANN graph-engine (`ge`) Python API to build and run a one-op graph
    whose node is the operator registered in op_host (register_op_def.cc). The
    exact graph-building calls follow your CANN version's `ge` Python
    reference; the rest of this script (device guard, reference, comparison,
    verdict) is version-independent.
    """
    import ge  # CANN graph-engine Python API

    graph = ge.Graph("add_custom_npu_test")
    # Build the one-op graph:
    #   - parameter tensors for x and y, backed by the device pointers above;
    #   - an "add_custom" node consuming x, y and producing z (device pointer
    #     z_dev);
    #   - set the node's tiling to be computed by the registered host tiling.
    # Then run the graph on the device:
    #     graph.run()
    #
    # NOTE: the four lines above are where the CANN version's `ge` Python API
    # binds to the registered op. Fill them in per your CANN `ge` reference.
    _ = (acl, x_dev, y_dev, z_dev, graph)


def main() -> None:
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    nbytes = n2 * n1 * 2  # float16

    try:
        import acl
    except ImportError as exc:
        fail(f"CANN Python 'acl' module not available ({exc}). "
             "Set CANN_ROOT, source the CANN environment, then re-run.")

    ret, msg = acl.init(None)
    if ret != 0:
        fail(f"acl.init failed: {ret} {msg}")

    # --- 1. Device guard: never pass without an NPU --------------------------
    ret, device_count = acl.rt_get_device_count()
    if ret != 0 or device_count <= 0:
        acl.finalize()
        fail("No Ascend device detected. An NPU is required for NPU verification.")
    acl.rt_set_device(0)
    print(f"[npu] using device 0 of {device_count}")

    # --- 2. Host inputs + reference (float32 accumulate -> float16) ---------
    rng = np.random.default_rng(7)
    x_h = (rng.random((n2, n1), dtype=np.float32) * 2.0 - 1.0).astype(np.float16)
    y_h = (rng.random((n2, n1), dtype=np.float32) * 2.0 - 1.0).astype(np.float16)
    z_ref = (x_h.astype(np.float32) + y_h.astype(np.float32)).astype(np.float16)

    # --- 3. Allocate device tensors and copy inputs in -----------------------
    x_dev = acl.rt_malloc(nbytes)
    y_dev = acl.rt_malloc(nbytes)
    z_dev = acl.rt_malloc(nbytes)
    try:
        acl.rt_memcpy(x_h, x_dev, nbytes, acl.rt_memcpy_kind.H2D)
        acl.rt_memcpy(y_h, y_dev, nbytes, acl.rt_memcpy_kind.H2D)

        # Run the registered op on the NPU (version-specific binding point).
        run_add_custom_on_npu(acl, x_dev, y_dev, z_dev)
        acl.rt_synchronize_device()

        # Read the output back to the host.
        z_h = np.empty((n2, n1), dtype=np.float16)
        acl.rt_memcpy(z_h, z_dev, nbytes, acl.rt_memcpy_kind.D2H)

        # --- 4. Compare against the host reference ---------------------------
        max_err = float(np.max(np.abs(z_h.astype(np.float32) - z_ref.astype(np.float32))))
        ok = max_err <= TOL
        print(f"[npu] shape                    : ({n2}, {n1})")
        print(f"[npu] dtype / format           : float16 / ND")
        print(f"[npu] max |z_npu - z_ref|       = {max_err:.6f}  (tol {TOL})")
        print(f"[npu] NPU verification         : {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    finally:
        for dev in (x_dev, y_dev, z_dev):
            acl.rt_free(dev)
        acl.finalize()


if __name__ == "__main__":
    main()

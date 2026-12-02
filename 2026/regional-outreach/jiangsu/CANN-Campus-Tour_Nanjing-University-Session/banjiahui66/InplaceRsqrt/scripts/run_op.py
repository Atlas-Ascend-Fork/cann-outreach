#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InplaceRsqrt - device run helper (ACL runtime, auxiliary script).

Runs the pre-built operator on an Ascend NPU and writes the in-place result
back to a host file for verify_result.py:

  1. acl init / set device / create stream
  2. H2D copy of the FP16 input tensor (4-D)
  3. launch the kernel IN PLACE (device buffer is both input and output)
  4. D2C copy of the overwritten tensor -> inplace_rsqrt_output.bin

Usage:
  source $ASCEND_HOME/set_env.sh          # exports PATH/LD_LIBRARY_PATH/python
  python3 scripts/run_op.py \
      --input  inplace_rsqrt_input.bin \
      --meta   inplace_rsqrt_meta.npy \
      --output inplace_rsqrt_output.bin \
      --op-lib /path/to/custom_op_package.so   # aclnn custom-op library
      --device 0

Kernel-launch binding
---------------------
CANN launches an AscendC operator through its packaged aclnn custom-op
interface. `launch_via_aclnn()` below implements that standard flow:

    aclnn<Op>GetWorkspace(tensor, stream, &workspace, &workspaceSize)
    aclOpExecutorCreate(...)
    aclnn<Op>(executor, stream)
    aclOpExecutorDestroy(...)

The library is expected to export `aclnnInplaceRsqrt` /
`aclnnInplaceRsqrtGetWorkspace`. If your CANN version or op packaging uses
different symbol names, adjust `SYMBOL_GET_WS` / `SYMBOL_LAUNCH` at the top
of that function - the memory management around it is version independent.

If `--op-lib` is not given (or symbol resolution fails) the script still
performs the full H2D transfer, reports that the launch binding is not
configured, and exits non-zero - it never reports a fake success.
"""
import argparse
import ctypes
import os
import sys

import numpy as np


def init_acl(device_id):
    import acl
    import aclrt
    acl.init(None)
    aclrt.set_device(device_id)
    return acl, aclrt


def launch_via_aclnn(op_lib_path, self_dev_ptr, size_bytes, stream, shape):
    """Launch the in-place kernel via the standard aclnn custom-op interface.

    Expects the op library to export:
      int32_t aclnnInplaceRsqrtGetWorkspace(tensor, stream, void**ws, uint64_t*wsSize)
      int32_t aclnnInplaceRsqrt(void* workspace, uint64_t wsSize, executor, stream)
    """
    import acl
    import aclrt

    SYMBOL_GET_WS = "aclnnInplaceRsqrtGetWorkspace"
    SYMBOL_LAUNCH = "aclnnInplaceRsqrt"

    lib = ctypes.CDLL(op_lib_path)
    for sym in (SYMBOL_GET_WS, SYMBOL_LAUNCH):
        if not hasattr(lib, sym):
            raise AttributeError(
                "symbol '%s' not found in %s - adjust SYMBOL_* for your "
                "CANN version / op packaging" % (sym, op_lib_path))

    # aclOpBaseTensor* describing the single in-place tensor.
    ndim = len(shape)
    shape_arr = (ctypes.c_int64 * ndim)(*shape)
    tensor = ctypes.c_void_p()
    # aclCreateOpBaseTensor(&t, addr, shape, ndim, FP16=1, ND=3)
    ret = acl.aclCreateOpBaseTensor(
        ctypes.byref(tensor), self_dev_ptr, shape_arr, ndim,
        acl.ACL_FLOAT16, acl.ACL_FORMAT_ND)
    if ret != 0:
        raise RuntimeError("aclCreateOpBaseTensor failed: %d" % ret)

    # 1) workspace query
    workspace = ctypes.c_void_p()
    workspace_size = ctypes.c_uint64(0)
    lib.aclnnInplaceRsqrtGetWorkspace.restype = ctypes.c_int32
    lib.aclnnInplaceRsqrtGetWorkspace.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64)]
    ret = lib.aclnnInplaceRsqrtGetWorkspace(
        tensor, stream, ctypes.byref(workspace), ctypes.byref(workspace_size))
    if ret != 0:
        raise RuntimeError("%s failed: %d" % (SYMBOL_GET_WS, ret))

    # 2) executor
    inputs = (ctypes.c_void_p * 1)(tensor)
    outputs = (ctypes.c_void_p * 1)(tensor)   # in-place: same tensor
    executor = ctypes.c_void_p()
    ret = acl.aclOpExecutorCreate(
        ctypes.byref(executor), workspace, workspace_size.value, stream,
        inputs, 1, outputs, 1)
    if ret != 0:
        raise RuntimeError("aclOpExecutorCreate failed: %d" % ret)

    # 3) launch
    lib.aclnnInplaceRsqrt.restype = ctypes.c_int32
    lib.aclnnInplaceRsqrt.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
    ret = lib.aclnnInplaceRsqrt(workspace, workspace_size.value, executor, stream)
    if ret != 0:
        raise RuntimeError("%s failed: %d" % (SYMBOL_LAUNCH, ret))

    acl.aclOpExecutorDestroy(executor)
    return True


def main():
    ap = argparse.ArgumentParser(description="Run InplaceRsqrt on an Ascend NPU.")
    ap.add_argument("--input", default="inplace_rsqrt_input.bin")
    ap.add_argument("--meta", default="inplace_rsqrt_meta.npy")
    ap.add_argument("--output", default="inplace_rsqrt_output.bin")
    ap.add_argument("--op-lib", default="", help="aclnn custom-op library (.so)")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    for p in (args.input, args.meta):
        if not os.path.exists(p):
            print("MISSING FILE: %s" % p)
            sys.exit(2)

    shape = tuple(np.load(args.meta).tolist())
    host_in = np.fromfile(args.input, dtype=np.float16).reshape(shape)
    n_bytes = host_in.nbytes

    acl, aclrt = init_acl(args.device)
    stream = aclrt.create_stream()

    dev = aclrt.malloc(n_bytes)
    aclrt.memcpy(dev, host_in, n_bytes, aclrt.ACL_MEMCPY_HOST_TO_DEVICE)

    launched = False
    if args.op_lib:
        try:
            launch_via_aclnn(args.op_lib, dev, n_bytes, stream, shape)
            launched = True
            print("kernel launched (in-place) on device %d" % args.device)
        except Exception as exc:  # noqa: BLE001 - report and degrade clearly
            print("kernel launch NOT performed: %s" % exc)
            print("hint: build the aclnn custom-op package for your CANN "
                  "version and pass it via --op-lib")
    else:
        print("no --op-lib given: H2D transfer done, kernel launch binding "
              "not configured")

    aclrt.synchronize_stream(stream)

    if launched:
        host_out = np.empty(shape, dtype=np.float16)
        aclrt.memcpy(host_out, dev, n_bytes, aclrt.ACL_MEMCPY_DEVICE_TO_HOST)
        host_out.tofile(args.output)
        print("wrote %s" % args.output)
    else:
        # Still copy back (unchanged data) so downstream steps are inspectable,
        # but clearly label the run as not-launched.
        host_out = np.empty(shape, dtype=np.float16)
        aclrt.memcpy(host_out, dev, n_bytes, aclrt.ACL_MEMCPY_DEVICE_TO_HOST)
        host_out.tofile(args.output)
        print("wrote %s (UNLAUNCHED: contains the copied input, not a result)"
              % args.output)

    aclrt.free(dev)
    aclrt.synchronize_stream(stream)
    aclrt.destroy_stream(stream)
    acl.finalize()

    sys.exit(0 if launched else 1)


if __name__ == "__main__":
    main()

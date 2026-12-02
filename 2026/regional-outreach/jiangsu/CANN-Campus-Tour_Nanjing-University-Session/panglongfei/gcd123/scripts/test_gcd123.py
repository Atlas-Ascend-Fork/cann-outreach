#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_gcd123.py — end-to-end NPU verification of the gcd123 operator.

This driver runs the INSTALLED gcd123 operator (built with build.sh and
installed via the custom_opp_*.run package) on an Ascend NPU through its
aclnn wrapper, for every case produced by gen_data.py, and compares the
result against the numpy golden.

Prerequisites:
  * CANN toolkit installed and sourced:  source <CANN>/bin/setenv.bash
  * gcd123 operator built and installed: ./build.sh <soc>  then  ./custom_opp_*.run
  * an Ascend NPU attached
  * CANN Python `acl` package importable (part of the toolkit)

Per case the driver:
  1. reads input_self_<name>.bin / input_other_<name>.bin (float16, original shapes)
  2. allocates GM for self / other / out and copies the inputs H2D
  3. builds aclnn tensor descriptors and queries the workspace size
  4. executes aclnnGcd123 on an aclrt stream
  5. copies the output D2H, writes output_<name>.bin
  6. compares against golden_<name>.bin using the shared rtol/atol check

The numeric comparison is imported from verify_result.py (single source of
truth for the tolerances).

Version notes: the aclnn C API (exact function names, argument order, and the
DataType / aclFormat enum values) can differ between CANN versions. The
constants below use the common values for a float16 / ND operator. Override
the wrapper library with the GCD123_ACLNN_LIB environment variable if your
install differs; the driver prints a clear diagnostic if a symbol is missing.
"""
import argparse
import ctypes
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_result import _compare  # noqa: E402  (shared tolerance check)

# --- Version-specific constants (adjust to match your CANN, if needed) ------
DT_FLOAT16 = 23   # ge::DataType / aclnn DataType for float16
FORMAT_ND = 4     # aclFormat::FORMAT_ND
ACLNN_OK = 0
# ----------------------------------------------------------------------------


def find_aclnn_lib():
    """Locate the installed aclnn wrapper (libcust_opapi*.so)."""
    env_lib = os.environ.get("GCD123_ACLNN_LIB")
    if env_lib and os.path.isfile(env_lib):
        return env_lib

    home = os.environ.get("ASCEND_HOME_PATH") or \
        os.environ.get("ASCEND_TOOLKIT_HOME") or ""
    patterns = []
    if home:
        patterns += [
            os.path.join(home, "opp", "pkg", "vendors", "*", "op_api",
                         "lib", "linux", "*", "libcust_opapi*.so"),
            os.path.join(home, "opp", "custom*", "op_api", "lib",
                         "linux", "*", "libcust_opapi*.so"),
        ]
    patterns += [
        "/usr/local/Ascend/ascend-toolkit/*/opp/pkg/vendors/*/op_api"
        "/lib/linux/*/libcust_opapi*.so",
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


class AclnnGcd123:
    """Thin ctypes binding to the installed aclnn wrapper for gcd123."""

    def __init__(self, lib_path):
        self.lib = ctypes.CDLL(lib_path)
        self.lib_path = lib_path
        self._bind()

    def _bind(self):
        lib = self.lib

        def needs(fn):
            try:
                getattr(lib, fn)
                return True
            except AttributeError:
                return False

        for fn in ("aclnnCreateTensorDesc", "aclnnSetTensorDescriptorData",
                   "aclnnDestroyTensorDesc", "aclnnGcd123GetWorkspaceSize",
                   "aclnnGcd123"):
            if not needs(fn):
                raise RuntimeError(
                    "symbol {} not found in {} — the aclnn wrapper was not "
                    "built/installed for this operator, or the CANN version "
                    "uses a different symbol name".format(fn, self.lib_path))

        lib.aclnnCreateTensorDesc.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int]
        lib.aclnnCreateTensorDesc.restype = ctypes.c_void_p

        lib.aclnnSetTensorDescriptorData.argtypes = [ctypes.c_void_p,
                                                     ctypes.c_void_p]
        lib.aclnnSetTensorDescriptorData.restype = ctypes.c_int

        lib.aclnnDestroyTensorDesc.argtypes = [ctypes.c_void_p]
        lib.aclnnDestroyTensorDesc.restype = None

        lib.aclnnGcd123GetWorkspaceSize.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
        lib.aclnnGcd123GetWorkspaceSize.restype = ctypes.c_int

        lib.aclnnGcd123.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p]
        lib.aclnnGcd123.restype = ctypes.c_int

    def _make_desc(self, shape, data_ptr):
        shape_arr = (ctypes.c_int64 * len(shape))(*shape)
        desc = self.lib.aclnnCreateTensorDesc(shape_arr, len(shape),
                                              DT_FLOAT16, FORMAT_ND)
        if not desc:
            raise RuntimeError("aclnnCreateTensorDesc returned NULL")
        self.lib.aclnnSetTensorDescriptorData(desc, data_ptr)
        return desc

    def run(self, stream, self_np, other_np, out_elements):
        """Execute the operator on already-allocated GM buffers.

        self_np / other_np are host float16 arrays; out_elements is the number
        of elements in the (broadcast) output. Returns the host float16 out.
        """
        from acl import aclrt

        self_ptr, _ = aclrt.malloc(self_np.nbytes)
        other_ptr, _ = aclrt.malloc(other_np.nbytes)
        out_ptr, _ = aclrt.malloc(out_elements * 2)  # float16 = 2 bytes

        aclrt.copy_h2d(self_ptr, self_np.nbytes, self_np, self_np.nbytes, stream)
        aclrt.copy_h2d(other_ptr, other_np.nbytes, other_np, other_np.nbytes, stream)

        self_desc = self._make_desc(self_np.shape, self_ptr)
        other_desc = self._make_desc(other_np.shape, other_ptr)
        out_shape = (1,) * (self_np.ndim)
        out_desc = self._make_desc((out_elements,), out_ptr)  # 1-D flat out

        ws_size = ctypes.c_uint64(0)
        ret = self.lib.aclnnGcd123GetWorkspaceSize(
            self_desc, other_desc, out_desc, ws_size, stream)
        if ret != ACLNN_OK:
            raise RuntimeError("aclnnGcd123GetWorkspaceSize failed: {}".format(ret))

        ws_ptr = ctypes.c_void_p(None)
        if ws_size.value > 0:
            ws_ptr, _ = aclrt.malloc(ws_size.value)

        ret = self.lib.aclnnGcd123(ws_ptr, ws_size.value, self_desc, other_desc,
                                   out_desc, stream)
        if ret != ACLNN_OK:
            raise RuntimeError("aclnnGcd123 failed: {}".format(ret))

        aclrt.synchronize_stream(stream)

        out_np = np.empty(out_elements, dtype=np.float16)
        aclrt.copy_d2h(out_np, out_elements * 2, out_ptr, out_elements * 2, stream)
        aclrt.synchronize_stream(stream)

        for d in (self_desc, other_desc, out_desc):
            self.lib.aclnnDestroyTensorDesc(d)
        return out_np


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(here)
    parser = argparse.ArgumentParser(
        description="Run the installed gcd123 operator on the NPU and verify.")
    parser.add_argument("--data-dir",
                        default=os.path.join(project_root, "data"),
                        help="directory produced by gen_data.py")
    parser.add_argument("--device", type=int, default=0, help="Ascend device id")
    args = parser.parse_args()

    lib_path = find_aclnn_lib()
    if not lib_path:
        print("ERROR: could not locate the aclnn wrapper (libcust_opapi*.so).")
        print("Build and install the operator first, or set GCD123_ACLNN_LIB.")
        sys.exit(2)
    print("Using aclnn wrapper: {}".format(lib_path))

    manifest_path = os.path.join(args.data_dir, "cases.json")
    if not os.path.isfile(manifest_path):
        print("ERROR: {} not found — run gen_data.py first.".format(manifest_path))
        sys.exit(2)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    import acl
    from acl import aclrt
    acl.init()
    aclrt.set_device(args.device)
    stream = aclrt.create_stream()

    op = AclnnGcd123(lib_path)

    all_ok = True
    for case in manifest["cases"]:
        name = case["name"]
        self_np = np.fromfile(
            os.path.join(args.data_dir, "input_self_{}.bin".format(name)),
            dtype=np.float16).reshape(case["self_shape"])
        other_np = np.fromfile(
            os.path.join(args.data_dir, "input_other_{}.bin".format(name)),
            dtype=np.float16).reshape(case["other_shape"])

        try:
            out_np = op.run(stream, self_np, other_np, case["out_elements"])
        except Exception as exc:  # noqa: BLE001 - report and continue
            print("[{}] ERROR: {}".format(name, exc))
            all_ok = False
            continue

        out_path = os.path.join(args.data_dir, "output_{}.bin".format(name))
        out_np.reshape(-1).tofile(out_path)
        golden_path = os.path.join(args.data_dir, "golden_{}.bin".format(name))
        ok = _compare(out_path, golden_path, label=name)
        all_ok = all_ok and ok

    aclrt.synchronize()
    print("\nOverall: {}".format("PASS" if all_ok else "FAIL"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

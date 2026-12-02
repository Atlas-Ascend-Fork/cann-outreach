# -*- coding: utf-8 -*-
"""
test_add_custom.py

Functional verification for the add_custom operator (z = x + y), run on the
Ascend NPU via torch_npu.

Prerequisites:
  1. CANN environment sourced (ASCEND_HOME_PATH is set), e.g.
         source /usr/local/Ascend/ascend-toolkit/set_env.sh
  2. The operator has been built and packaged:  ./build.sh
  3. ASCEND_CUSTOM_OPP_PATH points to the generated op_package (the
     test_add_custom.sh wrapper does this for you).

The script builds random float16 2D tensors on the NPU, invokes the custom
operator, and compares the result against the reference x + y with a small
tolerance (fp16). All cases must pass for the script to exit 0.
"""
import sys

import torch
import torch_npu

# fp16 tolerance
ATOL = 1e-2
RTOL = 1e-2


def run_case(shape):
    """Run add_custom for one shape and check it against the reference."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)

    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float16, device=device)
    y = torch.randn(*shape, dtype=torch.float16, device=device)

    # Invoke the custom operator (torch_npu wrapper for 'add_custom').
    # NOTE: if your CANN/torch_npu version exposes the custom op under a
    #       different entry point, adjust only this call.
    z = torch_npu.npu_add_custom(x, y)

    # Reference computed in fp32, then cast back to fp16.
    ref = (x.float() + y.float()).to(torch.float16)

    max_err = (z.float() - ref.float()).abs().max().item()
    ok = bool(torch.allclose(z.float(), ref.float(), atol=ATOL, rtol=RTOL))
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] add_custom shape={tuple(shape)} max_abs_err={max_err:.6f}")
    return ok


def main():
    shapes = [(1, 128), (2, 512), (4, 1024), (8, 256), (3, 37)]
    results = [run_case(s) for s in shapes]

    if all(results):
        print("==> All add_custom tests PASSED")
        return 0
    print("==> Some add_custom tests FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())

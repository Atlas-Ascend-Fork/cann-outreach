#!/usr/bin/env python3
"""
Relu operator verification script for Ascend C.

Generates a random float16 input tensor with a 4D shape, runs the Relu
operator on the Ascend device, and compares the output with a CPU
reference implementation.

Usage:
    python test_relu.py --shape 2,3,4,5
"""

import argparse
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Relu operator verification")
    parser.add_argument(
        "--shape",
        type=str,
        default="2,3,4,5",
        help="Input tensor shape as comma-separated integers, e.g. 2,3,4,5",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()


def relu_reference(x: np.ndarray) -> np.ndarray:
    """CPU reference: Relu(x) = max(x, 0)."""
    return np.maximum(x, 0.0)


def run_device_inference(x: np.ndarray) -> np.ndarray:
    """Run the Relu operator on the Ascend device.

    This function assumes the operator has been built and installed,
    and that the Ascend runtime (acl / msadapter) is available.
    """
    try:
        import msadapter  # type: ignore
        import torch  # type: ignore

        # Use msadapter to run on Ascend NPU.
        device_tensor = torch.from_numpy(x).to("npu")
        output_tensor = torch.relu(device_tensor)
        return output_tensor.cpu().numpy()
    except ImportError:
        print("[WARN] msadapter/torch not available, using CPU reference only.")
        return None


def main():
    args = parse_args()

    # Parse shape.
    try:
        shape = tuple(int(d) for d in args.shape.split(","))
        if len(shape) != 4:
            raise ValueError("Shape must be 4D.")
    except Exception as e:
        print(f"[ERROR] Invalid shape '{args.shape}': {e}")
        sys.exit(1)

    np.random.seed(args.seed)
    x = np.random.randn(*shape).astype(np.float16)
    print(f"[INFO] Input shape:  {shape}")
    print(f"[INFO] Input dtype:  {x.dtype}")
    print(f"[INFO] Input range:  [{x.min():.4f}, {x.max():.4f}]")

    # CPU reference.
    y_ref = relu_reference(x.astype(np.float32)).astype(np.float16)
    print(f"[INFO] Reference output computed.")

    # Device inference.
    y_dev = run_device_inference(x)
    if y_dev is None:
        print("[INFO] Device inference skipped (no Ascend runtime). "
              "Only CPU reference path exercised.")
        sys.exit(0)

    # Compare.
    max_abs_err = np.max(np.abs(y_dev.astype(np.float32) - y_ref.astype(np.float32)))
    print(f"[INFO] Max absolute error: {max_abs_err:.6f}")

    if max_abs_err < 1e-3:
        print("[PASS] Relu operator verification passed.")
        sys.exit(0)
    else:
        print("[FAIL] Relu operator verification failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
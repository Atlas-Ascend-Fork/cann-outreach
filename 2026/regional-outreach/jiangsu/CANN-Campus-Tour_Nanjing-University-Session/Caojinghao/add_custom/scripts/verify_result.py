import sys

import numpy as np


def main():
    if len(sys.argv) != 3:
        print("usage: python3 verify_result.py <output_z.bin> <golden_z.bin>")
        sys.exit(1)

    result = np.fromfile(sys.argv[1], dtype=np.float16)
    golden = np.fromfile(sys.argv[2], dtype=np.float16)

    if result.shape != golden.shape:
        print(f"[FAIL] shape mismatch: result {result.shape} vs golden {golden.shape}")
        sys.exit(2)

    equal = np.array_equal(result, golden)
    max_diff = np.max(np.abs(result.astype(np.float32) - golden.astype(np.float32))) if result.size else 0.0
    status = "PASS" if equal else "FAIL"
    print(f"[{status}] count={result.size}, max_abs_diff={max_diff}")
    sys.exit(0 if equal else 3)


if __name__ == "__main__":
    main()

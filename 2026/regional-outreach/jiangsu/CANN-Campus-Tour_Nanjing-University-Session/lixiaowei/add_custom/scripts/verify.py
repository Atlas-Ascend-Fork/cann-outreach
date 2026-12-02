"""Compare a device output against the FP16 reference for two input .npy files."""
import argparse
import numpy as np

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("x", "y", "z"):
        parser.add_argument(name)
    args = parser.parse_args()
    x, y, z = (np.load(path, allow_pickle=False) for path in (args.x, args.y, args.z))
    if x.ndim != 2 or x.shape != y.shape or x.shape != z.shape:
        raise ValueError("Expected three identical 2-D shapes")
    if any(t.dtype != np.float16 for t in (x, y, z)):
        raise ValueError("Expected float16")
    np.testing.assert_array_equal(z, np.add(x, y, dtype=np.float16))
    print("PASS", z.shape)

if __name__ == "__main__":
    main()

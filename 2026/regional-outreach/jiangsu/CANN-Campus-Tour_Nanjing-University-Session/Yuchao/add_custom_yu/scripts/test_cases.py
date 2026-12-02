"""Generate raw half inputs and check the actual NPU executable against NumPy."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, help="path to compiled add_custom")
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())
    rng = np.random.default_rng(20261122)
    shapes = [(0, 7), (1, 1), (1, 15), (1, 16), (1, 17),
              (3, 7), (1, 4095), (1, 4096), (1, 4097), (1, 8191), (1, 8192), (1, 8193), (1, 10003), (128, 256)]
    with tempfile.TemporaryDirectory(prefix="add_custom_") as temp:
        root = Path(temp)
        for shape in shapes:
            x = rng.uniform(-10, 10, shape).astype(np.float16)
            y = rng.uniform(-10, 10, shape).astype(np.float16)
            xp, yp, zp = (root / name for name in ("x.bin", "y.bin", "z.bin"))
            x.astype("<f2").tofile(xp)
            y.astype("<f2").tofile(yp)
            subprocess.run([exe, *map(str, shape), str(xp), str(yp), str(zp)], check=True)
            actual = np.fromfile(zp, dtype="<f2").reshape(shape)
            expected = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
            np.testing.assert_array_equal(actual, expected)
            print(f"PASS {shape}")
    print(f"All {len(shapes)} NPU cases passed.")


if __name__ == "__main__":
    main()

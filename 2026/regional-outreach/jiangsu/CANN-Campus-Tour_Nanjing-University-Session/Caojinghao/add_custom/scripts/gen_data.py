import os

import numpy as np

SHAPE = (8, 2048)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    x = np.random.uniform(-100, 100, SHAPE).astype(np.float16)
    y = np.random.uniform(-100, 100, SHAPE).astype(np.float16)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x_path = os.path.join(OUTPUT_DIR, "input_x.bin")
    y_path = os.path.join(OUTPUT_DIR, "input_y.bin")
    golden_path = os.path.join(OUTPUT_DIR, "golden_z.bin")
    x.tofile(x_path)
    y.tofile(y_path)
    golden.tofile(golden_path)

    print(f"shape={SHAPE}, dtype=float16")
    print(f"x      -> {x_path}")
    print(f"y      -> {y_path}")
    print(f"golden -> {golden_path}")


if __name__ == "__main__":
    main()

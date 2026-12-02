"""Generate float16 inputs and the GCD golden output for Gcd123."""

from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SELF_SHAPE = (2, 3, 1, 4)
OTHER_SHAPE = (1, 3, 5, 1)


def main():
    rng = np.random.default_rng(2026)
    self_i = rng.integers(1, 300, size=SELF_SHAPE, dtype=np.int32)
    other_i = rng.integers(1, 300, size=OTHER_SHAPE, dtype=np.int32)

    self_fp16 = self_i.astype(np.float16)
    other_fp16 = other_i.astype(np.float16)
    golden = np.gcd(self_i, other_i).astype(np.float16)

    self_fp16.tofile(BASE_DIR / "input_self.bin")
    other_fp16.tofile(BASE_DIR / "input_other.bin")
    golden.tofile(BASE_DIR / "golden.bin")

    print("self:", self_fp16.shape, "other:", other_fp16.shape, "out:", golden.shape)


if __name__ == "__main__":
    main()

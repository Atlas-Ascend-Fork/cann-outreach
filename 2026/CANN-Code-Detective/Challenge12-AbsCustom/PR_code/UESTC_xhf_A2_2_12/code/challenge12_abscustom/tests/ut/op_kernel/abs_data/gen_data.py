#!/usr/bin/env python3

from pathlib import Path

import numpy as np


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent
    (data_dir / "float32_output_abs_0.bin").unlink(missing_ok=True)

    rng = np.random.default_rng(12)
    inputs = rng.uniform(-8, 8, size=(8, 2048)).astype(np.float32)
    limits = np.finfo(np.float32)
    inputs.flat[:8] = [0.0, -0.0, 1.0, -1.0, limits.tiny, -limits.tiny, limits.max, -limits.max]
    inputs.tofile(data_dir / "float32_input_abs_x.bin")
    np.abs(inputs.astype(np.float64)).astype(inputs.dtype).tofile(data_dir / "float32_golden_abs.bin")

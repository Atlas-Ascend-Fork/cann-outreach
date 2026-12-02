#!/usr/bin/env python3
"""Deterministic nonnegative inputs, including zeros and small/large values."""
from pathlib import Path
import numpy as np

def impl(x):
    return np.sqrt(x.astype(np.float64)).astype(x.dtype)

def generate(directory=Path('.')):
    directory = Path(directory)
    rng = np.random.default_rng(20261104)
    values = np.exp(rng.uniform(-12.0, 9.0, 16384)).astype(np.float32)
    values[:8] = [0.0, 1e-8, 0.25, 1.0, 2.0, 4.0, 81.0, 10000.0]
    values.tofile(directory / 'float32_input_sqrt_x.bin')
    impl(values).tofile(directory / 'float32_golden_sqrt.bin')
    return values

if __name__ == '__main__':
    generate()
    print('Generated deterministic float32 Sqrt input and reference')

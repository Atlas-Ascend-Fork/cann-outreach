import argparse
from pathlib import Path

import numpy as np

import reference


ROOT = Path(__file__).resolve().parent
# Dtype, shape, scalar value, absolute/relative tolerance, allowed mismatch fraction.
CASES = {
    'fp32': ('float32', (8, 2048), 0.5, 1e-4, 1e-4),
    'fp16': ('float16', (8, 2048), -0.1, 1e-3, 0.0),
    'fp16-tail': ('float16', (3, 43), -0.1, 1e-3, 0.0),
}


def generate(directory, dtype, shape, value):
    rng = np.random.default_rng(42)
    for folder in ('input', 'output', 'golden'):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    (directory / 'output' / 'y.bin').unlink(missing_ok=True)

    inputs = []
    for name, bound in (('input', 10), ('x1', 5), ('x2', 5)):
        array = rng.uniform(-bound, bound, shape).astype(dtype)
        (directory / 'input' / (name + '.bin')).write_bytes(array.tobytes())
        inputs.append(array)

    golden = reference.impl(*inputs, value=float(np.float32(value)))
    if golden.dtype != dtype or golden.shape != shape:
        raise ValueError('reference dtype/shape mismatch: y.bin')
    (directory / 'golden' / 'y.bin').write_bytes(golden.tobytes())


def verify(directory, dtype, shape, tolerance, mismatch_fraction):
    name = 'y.bin'
    for folder in ('output', 'golden'):
        actual = {p.name for p in (directory / folder).iterdir()}
        if actual != {name}:
            raise ValueError(f'unexpected or missing files in {folder}')

    raw = (directory / 'output' / name).read_bytes()
    golden = (directory / 'golden' / name).read_bytes()
    expected_bytes = int(np.prod(shape)) * dtype.itemsize
    if len(raw) != expected_bytes or len(golden) != expected_bytes:
        raise ValueError('exact byte size mismatch: ' + name)

    actual, expected = (np.frombuffer(data, dtype=dtype).astype(np.float64) for data in (raw, golden))
    close = np.isclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True)
    mismatches = int(np.count_nonzero(~close))
    passed = mismatches <= mismatch_fraction * actual.size
    print(f'{"PASS" if passed else "FAIL"} {dtype} {shape}, mismatched={mismatches}/{actual.size}')
    return 0 if passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('generate', 'verify'))
    parser.add_argument('--case', choices=CASES, default='fp32')
    parser.add_argument('--directory', type=Path, default=ROOT / 'build-npu')
    args = parser.parse_args()
    dtype_name, shape, value, tolerance, mismatch_fraction = CASES[args.case]
    dtype = np.dtype(dtype_name)
    try:
        if args.action == 'generate':
            generate(args.directory, dtype, shape, value)
        else:
            raise SystemExit(verify(args.directory, dtype, shape, tolerance, mismatch_fraction))
    except (OSError, ValueError) as error:
        print('SAMPLE ERROR: ' + str(error))
        raise SystemExit(2)

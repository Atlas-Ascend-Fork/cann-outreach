import sys
import numpy as np

rng = np.random.default_rng(2026)
n = 8 * 2048
x = rng.uniform(-10, 10, n).astype('float32')
b = rng.uniform(-10, 10, n).astype('float32')
x[:4] = [-10, 0, 3, 10]
b[:4] = [10, 0, -5, 10]
expected = np.maximum(x + b, 0)

if sys.argv[1:] == ['check']:
    y = np.fromfile('output.bin', dtype='float32')
    assert y.shape == expected.shape and np.isfinite(y).all()
    np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)
    print('PASS', n, 'max_abs_error=%.8g' % np.max(np.abs(y - expected)))
elif sys.argv[1:] == ['gen']:
    x.tofile('x.bin')
    b.tofile('b.bin')
else:
    raise SystemExit('python3 data.py gen|check')

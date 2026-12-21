import sys
import numpy as np

rng = np.random.default_rng(2026)
n = 8 * 2048 * 100
x = rng.uniform(-10, 10, n).astype('float32')
x[:4] = [-10, -1, 0, 10]
expected = np.where(x < 0, 0.1 * x, x)

if sys.argv[1:] == ['check']:
    y = np.fromfile('output.bin', dtype='float32')
    assert y.shape == expected.shape and np.isfinite(y).all()
    np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)
    print('PASS', n, 'max_abs_error=%.8g' % np.max(np.abs(y - expected)))
elif sys.argv[1:] == ['gen']:
    x.tofile('x.bin')
else:
    raise SystemExit('python3 data.py gen|check')

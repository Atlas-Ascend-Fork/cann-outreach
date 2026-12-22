import numpy as np


def impl(x):
    dtype = x.dtype
    return np.tanh(x.astype(np.float64)).astype(dtype)

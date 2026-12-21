import numpy as np
from ml_dtypes import bfloat16


def impl(x1, x2, gamma, epsilon=1e-06):
    x_fp32 = np.asarray(
        x1,
        dtype=np.float32
    ) + np.asarray(x2, dtype=np.float32)
    mean_sq = np.mean(x_fp32 * x_fp32, axis=-1, dtype=np.float32)
    rstd = (1.0 / np.sqrt(mean_sq + np.float32(epsilon))).astype(np.float32)
    y_fp32 = x_fp32 * rstd[
        ...,
        np.newaxis
    ] * np.asarray(gamma, dtype=np.float32)
    return (
        y_fp32.astype(np.dtype(bfloat16)),
        rstd,
        x_fp32.astype(np.dtype(bfloat16))
    )

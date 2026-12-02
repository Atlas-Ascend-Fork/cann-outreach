import numpy as np


def impl(x, negative_slope=0.01):
    """CPU 标杆：y = max(x, 0) + alpha * min(x, 0)。
    用 float64 中间计算，最后一次性转回输入 dtype，避免多次舍入。"""
    dtype = x.dtype
    x64 = x.astype(np.float64)
    pos = np.maximum(x64, np.float64(0.0))
    neg = np.minimum(x64, np.float64(0.0))
    y = pos + np.float64(negative_slope) * neg
    return y.astype(dtype)


if __name__ == "__main__":
    # 边界自测：正/负/零/正负零/大负值
    cases = np.array([3.0, -3.0, 0.0, -0.0, 1e-4, -1e4, 10.0, -10.0], dtype=np.float32)
    got = impl(cases, 0.01)
    want = np.array([3.0, -0.03, 0.0, -0.0, 1e-4, -100.0, 10.0, -0.1], dtype=np.float32)
    print("max_abs_diff =", float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64)))))

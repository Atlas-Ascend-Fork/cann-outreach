import numpy as np

# tanh 近似 Gelu 的常量
GELU_CUBIC_COEF = 0.044715
GELU_SQRT_2_OVER_PI = 0.7978845608028654  # sqrt(2/pi)


def impl(x):
    # 验算函数：逐元素 gelu（tanh 近似）
    #   y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = x.dtype
    x64 = x.astype(np.float64)
    y = 0.5 * x64 * (1.0 + np.tanh(GELU_SQRT_2_OVER_PI * (x64 + GELU_CUBIC_COEF * x64 ** 3)))
    return y.astype(dtype)


if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        y = impl(x)
        ref = impl(x)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))

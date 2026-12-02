import numpy as np

def impl(input, x1, x2, value=1.0):
    # 验算函数：逐元素三输入组合计算 y = input + value * x1 * x2
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = input.dtype
    input64 = input.astype(np.float64)
    x164 = x1.astype(np.float64)
    x264 = x2.astype(np.float64)
    y = input64 + np.float64(value) * x164 * x264
    return y.astype(dtype)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        rng = np.random.default_rng(0)
        input = rng.uniform(-10, 10, (8, 2)).astype(dtype)
        x1 = rng.uniform(-10, 10, (8, 2)).astype(dtype)
        x2 = rng.uniform(-10, 10, (8, 2)).astype(dtype)
        y = impl(input, x1, x2, 1.1)
        ref = (input.astype(np.float64) + 1.1 * x1.astype(np.float64) * x2.astype(np.float64)).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, input.shape, y.dtype, ok))

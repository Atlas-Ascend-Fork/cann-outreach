import numpy as np

def impl(x):
    # 验算函数：逐元素计算自然指数 y = e^x
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = x.dtype
    x64 = x.astype(np.float64)
    y = np.exp(x64)
    return y.astype(dtype)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        rng = np.random.default_rng(0)
        # e^x 随 x 指数增长，大输入会在 float16 下溢出为 inf，故取小范围 [-3, 3]
        x = rng.uniform(-3, 3, (8, 2)).astype(dtype)
        y = impl(x)
        ref = np.exp(x.astype(np.float64)).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))

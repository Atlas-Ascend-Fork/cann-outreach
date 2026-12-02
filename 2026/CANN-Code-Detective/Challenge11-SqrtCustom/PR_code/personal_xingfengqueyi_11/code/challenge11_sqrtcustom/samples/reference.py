import numpy as np

def impl(x):
    # 验算函数：逐元素计算平方根 y = sqrt(x)
    # 输入约束：x >= 0（平方根仅对非负实数有定义）
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = x.dtype
    x64 = x.astype(np.float64)
    y = np.sqrt(x64)
    return y.astype(dtype)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 100, (8, 2)).astype(dtype)
        y = impl(x)
        ref = np.sqrt(x.astype(np.float64)).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))

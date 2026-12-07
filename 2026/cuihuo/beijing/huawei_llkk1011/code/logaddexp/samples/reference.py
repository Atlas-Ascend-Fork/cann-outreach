import numpy as np

def impl(x, y):
    # 验算函数：逐元素 logaddexp，y = log(exp(x) + exp(y))
    # 使用 log-sum-exp 稳定形式，中间全程 float64，最后一次性转回输入 dtype
    #   m = max(x, y)
    #   z = m + log1p(exp(-(|x - y|)))
    dtype = x.dtype
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    m = np.maximum(x64, y64)
    t = np.exp(-np.abs(x64 - y64))
    z = m + np.log1p(t)
    return z.astype(dtype)

if __name__ == "__main__":
    cases = [
        ("standard",       (8, 2048),    -10.0,  10.0),
        ("overflow-range", (8, 2048),    100.0, 200.0),
        ("non-divisible",  (3, 1001),    -10.0,  10.0),
        ("large-shape",    (4096, 2048), -10.0,  10.0),
    ]
    dtype = np.float32
    for name, shape, lo, hi in cases:
        x = np.random.uniform(lo, hi, shape).astype(dtype)
        y = np.random.uniform(lo, hi, shape).astype(dtype)
        z = impl(x, y)
        ref = np.logaddexp(x.astype(np.float64), y.astype(np.float64)).astype(dtype)
        ok = np.allclose(z, ref, atol=1e-3, rtol=1e-6)
        print("case={}, dtype={}, shape={}, output dtype={}, match={}".format(
            name, np.dtype(dtype).name, shape, z.dtype, ok))

    # 说明稳定形式的必要性：直接写 log(exp(x) + exp(y)) 在 x/y 较大时溢出为 inf
    x = np.array([200.0, 120.0], dtype=np.float32)
    y = np.array([150.0, 110.0], dtype=np.float32)
    naive = np.log(np.exp(x) + np.exp(y))
    stable = impl(x, y)
    print("naive={}, stable={}".format(naive, stable))
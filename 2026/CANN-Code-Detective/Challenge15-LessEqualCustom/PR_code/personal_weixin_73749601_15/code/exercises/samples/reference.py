import numpy as np

def impl(x1, x2):
    # 验算函数：逐元素比较 x1 <= x2，输出 bool 掩码
    return np.less_equal(x1, x2)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x1 = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        x2 = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        y = impl(x1, x2)
        ref = x1 <= x2
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x1.shape, y.dtype, ok))

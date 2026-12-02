import numpy as np

def impl(x, clip_value_min, clip_value_max):
    # 验算函数：逐元素数值裁剪 y = max(min(x, clip_value_max), clip_value_min)
    # 与 torch.clamp / 题目公式同序：先上界后下界
    x = x.astype(np.float64)
    clip_value_min = clip_value_min.astype(np.float64)
    clip_value_max = clip_value_max.astype(np.float64)
    return np.maximum(np.minimum(x, clip_value_max), clip_value_min)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        mn = np.random.uniform(-2, 0, (8, 2)).astype(dtype)
        mx = np.random.uniform(0, 2, (8, 2)).astype(dtype)
        y = impl(x, mn, mx).astype(dtype)
        ref = np.clip(x.astype(np.float64), mn.astype(np.float64), mx.astype(np.float64)).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))

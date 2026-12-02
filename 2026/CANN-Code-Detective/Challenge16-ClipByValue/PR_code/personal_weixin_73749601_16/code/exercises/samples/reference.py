import numpy as np

def impl(x, clip_value_min, clip_value_max):
    # 验算函数：数值裁剪 y = max(min(x, clip_value_max), clip_value_min)
    # float64 中间计算，最后转回输入 dtype（裁剪为元素选择，转换无损）
    dtype = x.dtype
    x64 = x.astype(np.float64)
    min64 = np.broadcast_to(np.asarray(clip_value_min, dtype=np.float64), x.shape)
    max64 = np.broadcast_to(np.asarray(clip_value_max, dtype=np.float64), x.shape)
    y = np.minimum(x64, max64)
    y = np.maximum(y, min64)
    return y.astype(dtype)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        mn = np.asarray(-2.0, dtype=dtype)
        mx = np.asarray(6.0, dtype=dtype)
        y = impl(x, mn, mx)
        ref = np.clip(x.astype(np.float64), mn.astype(np.float64), mx.astype(np.float64)).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))

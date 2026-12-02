import numpy as np

def impl(x, clip_value_min, clip_value_max):
    # 验算函数：逐元素数值裁剪 y = max(min(x, clip_value_max), clip_value_min)
    # min/max 是选数操作、无舍入，直接在输入 dtype 上计算即可与 NPU
    # 输出逐字节比对（fp32 -> float32，fp16 -> float16）
    return np.maximum(np.minimum(x, clip_value_max), clip_value_min)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        mn = np.random.uniform(-2, 0, (8, 2)).astype(dtype)
        mx = np.random.uniform(0, 2, (8, 2)).astype(dtype)
        y = impl(x, mn, mx).astype(dtype)
        ref = np.clip(x, mn, mx)
        ok = np.array_equal(y, ref) and y.dtype == dtype
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))

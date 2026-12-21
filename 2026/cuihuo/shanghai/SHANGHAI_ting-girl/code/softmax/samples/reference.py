import numpy as np

try:
    from ml_dtypes import bfloat16
except ImportError:  # 未安装 ml_dtypes 时用 float32 近似
    bfloat16 = np.float32

NP_DTYPE = {"float16": np.float16, "float32": np.float32, "bfloat16": bfloat16}


def impl(x, dim=-1):
    # 验算函数：沿指定维度计算 softmax，y_i = exp(x_i) / sum(exp(x_j))
    # 采用减最大值的稳定形式，中间全程 float64，最后一次性转回输入 dtype
    # dim 支持负数索引，语义与 torch.nn.functional.softmax 一致
    # 特殊值行为由 x - max(x) 的重整自然决定：
    #   切片含 +inf / 全为 -inf / 含 NaN -> 整切片 NaN；含 -inf 与有限值 -> 该位置为 0
    dtype = x.dtype
    x64 = x.astype(np.float64)
    m = np.max(x64, axis=dim, keepdims=True)
    e = np.exp(x64 - m)
    y = e / np.sum(e, axis=dim, keepdims=True)
    return y.astype(dtype)


if __name__ == "__main__":
    # 与 softmax.json 的 20 个 npu_case 一一对应：(case, dtype, shape, dim, low, high)
    cases = [
        (1,  "float16",  (1024, 1024),         -1,        -1.0,        1.0),
        (2,  "float32",  (2048, 2048),         -1,        -2.0,        2.0),
        (3,  "bfloat16", (4096, 4096),         -1,        -3.0,        3.0),
        (4,  "float16",  (8192, 8192),          0,       -10.0,       10.0),
        (5,  "float32",  (8192, 8192),          1,      -100.0,      100.0),
        (6,  "bfloat16", (31, 67, 127, 257),    2,        -5.0,        5.0),
        (7,  "float16",  (1023, 2047),         -1,        -0.1,        0.1),
        (8,  "float32",  (2049, 4097),         -1,        -1.0,        1.0),
        (9,  "bfloat16", (127, 257, 1023),     -2,        -0.5,        0.5),
        (10, "float16",  (1009, 1021),         -1,        -1.0,        2.0),
        (11, "float32",  (367, 373, 379),       1,       -50.0,      100.0),
        (12, "bfloat16", (11, 13, 17, 4001),   -1,        -3.0,        6.0),
        (13, "float16",  (1000003, 2),         -1,     -65504.0,    65504.0),
        (14, "float32",  (11, 13, 17, 67, 67), -1,       -10.0,       10.0),
        (15, "bfloat16", (3, 7, 11, 13, 1013), -1,         0.0,        0.0),
        (16, "float16",  (512, 2049),           0,        -0.5,        0.5),
        (17, "float32",  (255, 8193),           1,     -1000.0,     1000.0),
        (18, "bfloat16", (2, 511, 2049),       -1,        -0.2,        0.2),
        (19, "float16",  (4, 255, 2049),        1,     -65504.0,    65504.0),
        (20, "float32",  (2, 3, 17, 1024, 101), 3,       -20.0,       40.0),
    ]
    # 与 json 中 special_values 对应：替换数组前几个元素
    SPECIALS = {
        13: [-np.inf, np.inf, -np.inf, np.inf],   # inf 特殊值
        14: [np.nan, np.nan, np.nan, np.nan],     # nan 特殊值
    }

    rng = np.random.default_rng(20260918)
    with np.errstate(invalid="ignore"):
        for cid, dt_name, shape, dim, lo, hi in cases:
            np_dtype = NP_DTYPE[dt_name]
            x = rng.uniform(lo, hi, shape).astype(np_dtype)
            if cid in SPECIALS:
                flat = x.reshape(-1).copy()
                flat[:len(SPECIALS[cid])] = SPECIALS[cid]
                x = flat.reshape(shape)

            y = impl(x, dim)

            # 参考值：float64 下按 torch 语义重算，再转回输入 dtype
            x64 = x.astype(np.float64)
            e = np.exp(x64 - np.max(x64, axis=dim, keepdims=True))
            ref = (e / np.sum(e, axis=dim, keepdims=True)).astype(np_dtype)

            if cid in (13, 14):
                # 含 inf / nan 的切片整片输出 nan
                ok = bool(np.isnan(np.asarray(y, dtype=np.float64)).any())
                extra = "nan_ok={}".format(ok)
            else:
                # 常规切片：与参考一致、沿 dim 求和为 1、取值落在 [0, 1]
                ok = bool(np.allclose(y, ref, atol=1e-3, rtol=1e-3))
                sum_ok = bool(np.allclose(np.sum(y.astype(np.float64), axis=dim), 1.0, atol=1e-2))
                range_ok = bool(np.all(y >= 0) and np.all(y <= 1))
                extra = "sum1={}, in01={}".format(sum_ok, range_ok)

            print("case={:2d}, dtype={:8s}, shape={}, dim={}, output dtype={}, match={}, {}".format(
                cid, dt_name, shape, dim, np.asarray(y).dtype, ok, extra))
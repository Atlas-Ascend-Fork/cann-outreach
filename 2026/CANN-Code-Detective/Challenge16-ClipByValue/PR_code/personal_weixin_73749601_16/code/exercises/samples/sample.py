import numpy as np


def impl(x, clip_value_min, clip_value_max):
    # 样例实现：数值裁剪 y = max(min(x, clip_value_max), clip_value_min)
    return np.clip(x, clip_value_min, clip_value_max)


if __name__ == "__main__":
    # 生成输入数据与真值数据，供 NPU 侧比对
    np.random.seed(0)
    x = np.random.uniform(-10, 10, (8, 2048)).astype(np.float32)
    clip_value_min = np.random.uniform(-2, 0, (8, 2048)).astype(np.float32)
    clip_value_max = np.random.uniform(0, 6, (8, 2048)).astype(np.float32)
    golden = impl(x, clip_value_min, clip_value_max)
    x.tofile("input/x.bin")
    clip_value_min.tofile("input/clip_value_min.bin")
    clip_value_max.tofile("input/clip_value_max.bin")
    golden.tofile("output/y.bin")
    print("generate done: x/min/max float32 (8,2048), y float32")

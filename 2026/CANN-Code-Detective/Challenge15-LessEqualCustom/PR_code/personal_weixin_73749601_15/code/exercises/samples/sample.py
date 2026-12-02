import numpy as np


def impl(x1, x2):
    # 样例实现：逐元素比较 x1 <= x2，输出 bool 掩码
    return np.less_equal(x1, x2)


if __name__ == "__main__":
    # 生成输入数据与真值数据，供 NPU 侧比对
    np.random.seed(0)
    x1 = np.random.uniform(-10, 10, (8, 2048)).astype(np.float32)
    x2 = np.random.uniform(-10, 10, (8, 2048)).astype(np.float32)
    golden = impl(x1, x2)
    x1.tofile("input/x1.bin")
    x2.tofile("input/x2.bin")
    golden.tofile("output/y.bin")
    print("generate done: x1/x2 float32 (8,2048), y bool")

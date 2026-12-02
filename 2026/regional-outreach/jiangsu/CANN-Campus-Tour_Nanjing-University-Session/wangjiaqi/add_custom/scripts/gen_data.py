# add_custom —— 生成测试数据与 Golden（float16）
#
# 生成三个文件（二进制，row-major，与 ND 格式一致）：
#   x.bin : 输入 x
#   y.bin : 输入 y
#   z.bin : 期望输出 z = x + y（golden）
#
# 用法：
#   python3 gen_data.py [输出目录] [--shape N2,N1]
#   默认输出目录 ./data，默认形状 4,1024
import argparse
import os
import numpy as np


def gen_data_sample(output_path, shape):
    x = np.random.uniform(-100, 100, shape).astype(np.float16)
    y = np.random.uniform(-100, 100, shape).astype(np.float16)
    z = (x + y).astype(np.float16)  # golden

    x.tofile(os.path.join(output_path, "x.bin"))
    y.tofile(os.path.join(output_path, "y.bin"))
    z.tofile(os.path.join(output_path, "z.bin"))
    print(f"generated shape={shape} total={int(np.prod(shape))} elems -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="gen add_custom test data (float16)")
    parser.add_argument("output_path", nargs="?", default="./data",
                        help="输出目录（默认 ./data）")
    parser.add_argument("--shape", default="4,1024",
                        help="2 维形状 N2,N1（默认 4,1024）")
    args = parser.parse_args()

    shape = tuple(int(v) for v in args.shape.split(","))
    assert len(shape) == 2, "add_custom 规格为 2 维形状 [N2, N1]"

    os.makedirs(args.output_path, exist_ok=True)
    gen_data_sample(args.output_path, shape)

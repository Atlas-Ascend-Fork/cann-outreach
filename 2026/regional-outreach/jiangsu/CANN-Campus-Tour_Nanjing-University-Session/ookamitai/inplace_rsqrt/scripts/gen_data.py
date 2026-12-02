# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""InplaceRsqrt 测试数据生成。

用法（在 build 目录下执行，使输入输出路径与可执行文件的相对路径一致）:
    python3 ../scripts/gen_data.py [N4 N3 N2 N1] [--seed S]

产物:
    ./input/input_self.bin   float16 输入张量（同时也是算子的输出位置）
    ./output/golden.bin      float16 标杆
    ./output/golden_fp32.bin float32 标杆（供相对误差统计）

注意: rsqrt 的定义域为 x > 0，故生成的数据全部为正数。
"""

import os
import sys

import numpy as np

# 允许从任意工作目录调用本脚本（如 build/ 目录下 python3 ../scripts/gen_data.py）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import compute_golden  # noqa: E402

# 默认 shape，与 op_host/inplace_rsqrt.asc 中 main 的默认值保持一致
DEFAULT_SHAPE = (2, 16, 256, 1024)


def parse_args(argv):
    seed = 2026
    dims = []
    i = 0
    while i < len(argv):
        if argv[i] == "--seed":
            seed = int(argv[i + 1])
            i += 2
        elif argv[i].startswith("--seed="):
            seed = int(argv[i].split("=", 1)[1])
            i += 1
        else:
            dims.append(int(argv[i]))
            i += 1
    if len(dims) == 0:
        shape = DEFAULT_SHAPE
    elif len(dims) == 4:
        shape = tuple(dims)
    else:
        print("[ERROR] shape 必须是 4 个维度: N4 N3 N2 N1")
        sys.exit(1)
    return shape, seed


def main():
    shape, seed = parse_args(sys.argv[1:])
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    rng = np.random.default_rng(seed)
    total = int(np.prod(shape))

    # 对数均匀分布覆盖 [≈0.05, ≈20]，兼顾大小量级；全部为正数
    x = np.exp(rng.uniform(-3.0, 3.0, size=total)).astype(np.float16)
    # 掺入若干精确可验证的样本点
    exact = np.array([1.0, 4.0, 0.25, 16.0, 0.0625, 100.0], dtype=np.float16)
    x[: min(total, exact.size)] = exact[: min(total, exact.size)]
    x = x.reshape(shape)

    golden_fp16, golden_fp32 = compute_golden(x)

    x.tofile("input/input_self.bin")
    golden_fp16.tofile("output/golden.bin")
    golden_fp32.tofile("output/golden_fp32.bin")

    print(f"[INFO] shape={shape}, total={total} elements, dtype=float16")
    print(f"[INFO] input/input_self.bin   {x.nbytes} bytes")
    print(f"[INFO] output/golden.bin      {golden_fp16.nbytes} bytes")
    print(f"[INFO] output/golden_fp32.bin {golden_fp32.nbytes} bytes")
    print(f"[INFO] x range = [{float(x.min()):.6f}, {float(x.max()):.6f}]")


if __name__ == "__main__":
    main()

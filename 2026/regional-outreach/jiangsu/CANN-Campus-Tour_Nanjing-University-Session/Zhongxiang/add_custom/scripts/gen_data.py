# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""add_custom 测试数据生成脚本。

用法:
    python3 gen_data.py [N2] [N1]        # 默认 N2=512, N1=4096

产出（float16 紧凑二进制，行优先，无文件头）:
    input/input_x.bin     输入 x，shape [N2, N1]
    input/input_y.bin     输入 y，shape [N2, N1]
    output/golden.bin     参考结果 z = x + y，shape [N2, N1]
"""

import os
import sys

import numpy as np

from golden import compute_golden

DEFAULT_N2 = 512
DEFAULT_N1 = 4096
DTYPE = np.float16

# 固定随机种子，保证每次生成的数据一致，便于复现和对比
SEED = 2026


def main():
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N2
    n1 = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_N1

    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    rng = np.random.default_rng(SEED)
    # 标准正态分布采样后转 float16：数值量级约 ±4，不会溢出 fp16 的最大值 65504
    x = rng.standard_normal((n2, n1)).astype(DTYPE)
    y = rng.standard_normal((n2, n1)).astype(DTYPE)

    x.tofile("input/input_x.bin")
    y.tofile("input/input_y.bin")

    golden = compute_golden(x, y)
    golden.tofile("output/golden.bin")

    print(f"[gen_data] shape = [{n2}, {n1}], dtype = {np.dtype(DTYPE)}, "
          f"elements = {x.size}")
    print(f"[gen_data] input/input_x.bin : {x.shape}, {x.dtype}, {x.nbytes} bytes")
    print(f"[gen_data] input/input_y.bin : {y.shape}, {y.dtype}, {y.nbytes} bytes")
    print(f"[gen_data] output/golden.bin : {golden.shape}, {golden.dtype}, {golden.nbytes} bytes")


if __name__ == "__main__":
    main()

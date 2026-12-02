# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""测试数据生成 - AddCustom 算子。

覆盖三个 4 维 Shape，输入含正数、负数、零和 fp16 边界值，
保证加法路径（含进位、符号相反）都被打到。
"""

import os

import numpy as np

from golden import compute_golden

SHAPES = {
    "1_1_1_128": (1, 1, 1, 128),
    "1_4_32_64": (1, 4, 32, 64),
    "8_16_32_32": (8, 16, 32, 32),
}


def main():
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    rng = np.random.default_rng(seed=2026)

    for name, shape in SHAPES.items():
        # -10 ~ 10 的连续值，落在 fp16 精确表示的区间内
        x = rng.uniform(-10.0, 10.0, size=shape).astype(np.float16)
        y = rng.uniform(-10.0, 10.0, size=shape).astype(np.float16)

        # 在末尾塞入零与边界值，避免只测到普通数值
        x.reshape(-1)[-2:] = np.array([0.0, 65504.0], dtype=np.float16)
        y.reshape(-1)[-2:] = np.array([0.0, -65504.0], dtype=np.float16)

        x.tofile(os.path.join("input", f"input_x_{name}.bin"))
        y.tofile(os.path.join("input", f"input_y_{name}.bin"))

        golden = compute_golden(x, y)
        golden.tofile(os.path.join("output", f"golden_{name}.bin"))

        print(f"  Shape {name}: shape={shape}, elements={x.size}, "
              f"x_range=({x.min():.3f},{x.max():.3f}), y_range=({y.min():.3f},{y.max():.3f})")


if __name__ == "__main__":
    main()

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""add_custom 的 Golden（参考）计算。

gen_data.py 生成基准结果、verify_result.py 做精度比对，两处共用本函数，
保证"生成"和"校验"用的是同一份参考逻辑，避免验证脚本自己算错。

为什么中间用 float32 计算？
    float16 的尾数只有 10 bit，直接做 float16 + float16 会把两次舍入误差叠在一起；
    先用 float32 累加、最后统一舍入回 float16，才等价于硬件"内部高精度计算 + 结果
    舍入一次"的语义，这样参考值与 NPU 结果的差异只剩最后一次舍入。
"""

import numpy as np


def compute_golden(x1, x2):
    """z = x1 + x2 的参考实现。

    Args:
        x1, x2: numpy array（float16）

    Returns:
        与输入同 dtype 的参考输出
    """
    return (x1.astype(np.float32) + x2.astype(np.float32)).astype(x1.dtype)

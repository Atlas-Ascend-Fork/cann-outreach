# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""InplaceRsqrt 的标杆（golden）计算。

算子语义: self = 1 / sqrt(self)，原位覆盖输入。
标杆在 float32 下计算后再截断到 float16，既给出 float16 的参考结果，
也保留 float32 结果用于相对误差统计。
"""

import numpy as np


def compute_golden(x):
    """返回 (golden_fp16, golden_fp32)。

    Args:
        x: numpy array，float16 的输入张量（元素需 > 0）
    """
    x32 = x.astype(np.float32)
    g32 = 1.0 / np.sqrt(x32)
    return g32.astype(np.float16), g32

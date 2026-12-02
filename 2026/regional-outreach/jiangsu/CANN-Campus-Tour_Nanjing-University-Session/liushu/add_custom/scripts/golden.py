# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Golden 参考实现 - AddCustom 算子。

z[i] = x[i] + y[i]

参考值按 float32 累加后再转回 float16，与硬件 fp16 加法结果比较时
容差 rtol=1e-3 / atol=1e-4 足以覆盖舍入差异。
"""

import numpy as np


def compute_golden(x, y):
    """返回与输入同 shape、同 dtype(float16) 的参考输出。"""
    x32 = np.asarray(x, dtype=np.float32)
    y32 = np.asarray(y, dtype=np.float32)
    return (x32 + y32).astype(np.float16)

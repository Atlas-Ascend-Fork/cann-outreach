# ============================================================================
# Golden 计算 — add_custom 算子
# ============================================================================
#
# z = x + y 的参考实现：float32 相加后转回 float16。
#
# 与 kernel 对齐说明：
#   - x、y 均为 float16，其精确和可在 float32 中无损表示，
#     参考实现与 kernel 都对精确和做单次舍入到 float16，
#     因此在值域内结果应与 kernel 逐位一致；
#   - float16 溢出（> 65504）会产生 inf，属预期行为，
#     测试数据避免触发该场景。
# ============================================================================

import numpy as np


def compute_golden(x_arr, y_arr):
    """计算 add_custom 算子的参考输出：z[i] = x[i] + y[i]

    Args:
        x_arr: numpy array (float16)，形状 [N2, N1]
        y_arr: numpy array (float16)，形状 [N2, N1]

    Returns:
        numpy array (float16)，加法结果
    """
    z = x_arr.astype(np.float32) + y_arr.astype(np.float32)
    return z.astype(np.float16)

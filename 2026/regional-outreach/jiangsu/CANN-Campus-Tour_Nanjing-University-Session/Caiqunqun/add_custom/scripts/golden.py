# AddCustom Golden 计算（FP16）
#
# 功能: z = x + y
# 用于 NPU 结果对比的参考实现

import numpy as np


def compute_golden(x, y):
    """计算 add 的 golden 值

    Args:
        x: np.ndarray, dtype=np.float16, 输入张量 x
        y: np.ndarray, dtype=np.float16, 输入张量 y

    Returns:
        np.ndarray, dtype=np.float16, x + y 的结果
    """
    # 转换为 float32 计算避免 FP16 中间精度损失，再舍入回 float16
    x_f32 = x.astype(np.float32)
    y_f32 = y.astype(np.float32)
    result_f32 = x_f32 + y_f32
    return result_f32.astype(np.float16)

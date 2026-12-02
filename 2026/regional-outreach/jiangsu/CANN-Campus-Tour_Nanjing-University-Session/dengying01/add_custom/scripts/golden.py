# ============================================================================
# Golden 计算（参考实现，gen_data.py 引用）
# ============================================================================

def compute_golden(x1, x2):
    """计算算子的参考输出。

    Args:
        x1: numpy array（或 torch.Tensor）
        x2: numpy array（或 torch.Tensor）

    Returns:
        与输入同类型的参考输出，add_custom 即 x1 + x2
    """
    return x1 + x2

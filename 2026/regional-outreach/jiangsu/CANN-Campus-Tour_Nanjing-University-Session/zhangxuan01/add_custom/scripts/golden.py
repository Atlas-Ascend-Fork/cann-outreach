#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子的参考（golden）实现。

算子语义：z = x + y，逐元素加法。

参考实现与 NPU 上的计算语义保持一致：
  - 输入、输出均为 float16（IEEE 754 半精度）；
  - 用 float32 做中间加法，再按 round-to-nearest 转回 float16，
    与 fp16 向量加法指令的单次舍入结果一致；
  - x、y 必须同形状（逐元素运算，无广播）。
"""

import numpy as np

# 输入 / 输出的数据类型（与算子原型中的 DT_FLOAT16 对应）
DTYPE = np.float16


def add_golden(x, y):
    """按算子语义计算 z = x + y。

    :param x: 输入张量 x，任意维度，将转换为 float16
    :param y: 输入张量 y，形状需与 x 一致
    :return: float16 类型的 z = x + y
    """
    x16 = np.asarray(x, dtype=DTYPE)
    y16 = np.asarray(y, dtype=DTYPE)
    if x16.shape != y16.shape:
        raise ValueError("x 与 y 形状不一致: %s vs %s" % (x16.shape, y16.shape))
    return (x16.astype(np.float32) + y16.astype(np.float32)).astype(DTYPE)

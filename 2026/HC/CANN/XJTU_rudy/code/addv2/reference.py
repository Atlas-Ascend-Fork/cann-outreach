import json
from pathlib import Path
import numpy as np
SHAPE = (256, 256)
DTYPE = np.dtype('float16')


def impl(x1, x2):
    if x1.shape != SHAPE or x2.shape != SHAPE:
        raise ValueError('本题两个输入的 shape 均须为 [256, 256]')
    if x1.dtype != DTYPE or x2.dtype != DTYPE:
        raise ValueError('本题两个输入的 dtype 均须为 float16')
    return (x1.astype(np.float32) + x2.astype(np.float32)).astype(np.float16)

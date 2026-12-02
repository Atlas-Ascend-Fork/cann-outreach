#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

测试内容：
    1. 生成多个 2 维 float16 随机输入张量 x、y（ND 格式）；
    2. 调用 add_custom 算子计算 z = x + y；
    3. 将算子输出与 CPU（NumPy）参考结果比对，
       在 float16 容差范围内一致即通过。

用法：
    python3 scripts/test_add_custom.py
"""

import sys

import numpy as np

# 算子名称
OP_NAME = "add_custom"


def generate_inputs(shape, seed=0):
    """生成随机 float16 输入张量 x、y（ND 格式）"""
    rng = np.random.default_rng(seed)
    x = rng.random(shape, dtype=np.float16)
    y = rng.random(shape, dtype=np.float16)
    return x, y


def run_operator(x, y):
    """调用 add_custom 算子并返回结果张量（NumPy，CPU 侧）

    实际调用方式取决于算子的注册/加载方式（MindSpore 自定义算子、
    ACL 或自研运行时等）。下面给出基于 MindSpore 自定义算子的示例调用，
    若算子以其它方式注册，请在此替换为对应的调用入口。
    """
    try:
        import mindspore as ms

        ms.context.set_context(device_target="Ascend")
        X = ms.Tensor(x)
        Y = ms.Tensor(y)
        Z = getattr(ms.ops, OP_NAME)(X, Y)  # 需算子已注册到当前 MindSpore 环境
        return Z.asnumpy()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 调用 {OP_NAME} 失败：{exc}")
        raise


def verify(x, y, z, rtol=1e-2, atol=1e-3):
    """将算子输出与 CPU 参考结果比对，返回 (是否通过, 最大绝对差)"""
    expected = x.astype(np.float32) + y.astype(np.float32)
    actual = z.astype(np.float32)
    is_close = bool(np.allclose(actual, expected, rtol=rtol, atol=atol))
    max_diff = float(np.max(np.abs(actual - expected)))
    return is_close, max_diff


def main():
    shapes = [(2, 8), (8, 64), (16, 128)]
    all_pass = True
    for shape in shapes:
        x, y = generate_inputs(shape)
        z = run_operator(x, y)
        ok, max_diff = verify(x, y, z)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] shape={shape}, max_diff={max_diff:.6f}")
        if not ok:
            all_pass = False

    print("=" * 40)
    print("总体结果:", "PASS" if all_pass else "FAIL")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())

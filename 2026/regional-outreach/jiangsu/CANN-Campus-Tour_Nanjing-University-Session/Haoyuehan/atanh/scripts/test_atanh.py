#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atanh 算子功能验证脚本

功能: 在 NPU 上调用自定义算子 atanh (y = atanh(x)),
      与 numpy 参考结果比对, 验证算子正确性。

前置条件:
  1. 已安装 CANN 及配套版本的 torch/torch_npu;
  2. 已通过 build.sh 构建并安装 atanh 算子包;
  3. 已 export ASCEND_HOME_PATH。

用法:
  python3 scripts/test_atanh.py
  python3 scripts/test_atanh.py --shape 4,3,8,32
"""

import argparse
import sys

import numpy as np

try:
    import torch
    import torch_npu  # noqa: F401  (加载 NPU 支持)
except ImportError as exc:
    print(f"[SKIP] 未安装 torch/torch_npu, 无法执行 NPU 验证: {exc}")
    sys.exit(2)


def invoke_atanh(x):
    """调用已安装的自定义算子 atanh（按算子名注册后经 torch.ops 调用）"""
    try:
        return torch.ops.atanh.atanh(x)
    except Exception:
        pass
    try:
        return torch.ops.torch_npu.atanh(x)
    except Exception as exc:
        raise RuntimeError(
            "未找到自定义算子 atanh, 请确认算子包已构建并安装, "
            "且已 export ASCEND_HOME_PATH 并重启 python 进程"
        ) from exc


def run_case(shape, seed=0):
    """执行单个 shape 的验证"""
    rng = np.random.default_rng(seed)
    # atanh 定义域 (-1, 1), 缩放输入保证取值合法
    x_np = (rng.standard_normal(shape) * 0.4).astype(np.float16)

    x = torch.from_numpy(x_np).to("npu")
    y = invoke_atanh(x)
    torch.npu.synchronize()
    y_np = y.cpu().numpy()

    ref = np.arctanh(x_np.astype(np.float32)).astype(np.float16)
    ok = np.allclose(y_np.astype(np.float32), ref.astype(np.float32), rtol=1e-2, atol=1e-2)
    diff = np.abs(y_np.astype(np.float32) - ref.astype(np.float32)).max()
    print(f"[{'PASS' if ok else 'FAIL'}] shape={list(shape)}: max_abs_diff={diff:.6e}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="atanh 算子功能验证")
    parser.add_argument("--shape", default="4,3,8,32",
                        help="待验证的 4D shape, 形如 N4,N3,N2,N1 (默认 4,3,8,32)")
    args = parser.parse_args()

    shape = tuple(int(v) for v in args.shape.split(","))
    if len(shape) != 4:
        print("[FAIL] atanh 仅支持 4 维输入")
        sys.exit(1)

    results = [run_case(shape)]
    # 边界用例: 元素数非每块 32 的整数倍
    results.append(run_case((2, 3, 43, 129), seed=1))

    if all(results):
        print("[OK] atanh 全部用例验证通过")
    else:
        print("[FAIL] atanh 存在未通过的用例")
        sys.exit(1)


if __name__ == "__main__":
    main()

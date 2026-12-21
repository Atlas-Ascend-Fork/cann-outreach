#!/usr/bin/env python3
"""验证 add_custom 算子：构造 x、y，调用 NPU 执行 z = x + y，与 CPU 参考结果比对。

用法示例：
    python3 scripts/verify_add_custom.py --model output/add_custom.om --shape 8,16
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

try:
    import acl
    from npu_bridge.estimator import npu_ops
    import tensorflow as tf
except ImportError:
    print("ERROR: 缺少 ACL/TensorFlow 运行环境，请先安装并加载 CANN 运行依赖。", file=sys.stderr)
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify add_custom operator on Ascend NPU.")
    parser.add_argument("--model", type=str, default="output/add_custom.om", help="离线模型 .om 路径")
    parser.add_argument("--shape", type=str, default="8,16", help="输入 Shape，逗号分隔，例如 8,16")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对误差阈值")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对误差阈值")
    return parser.parse_args()


def parse_shape(shape_str: str) -> tuple:
    try:
        dims = tuple(int(d.strip()) for d in shape_str.split(",") if d.strip())
    except ValueError:
        raise ValueError(f"invalid shape: {shape_str}")
    if len(dims) != 2:
        raise ValueError(f"shape must be 2D, got {shape_str}")
    if any(d <= 0 for d in dims):
        raise ValueError(f"all dims must be positive, got {shape_str}")
    return dims


def main() -> int:
    args = parse_args()
    shape = parse_shape(args.shape)
    model_path = Path(args.model)

    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}", file=sys.stderr)
        return 1

    rng = np.random.default_rng(args.seed)
    x_cpu = rng.standard_normal(shape).astype(np.float16)
    y_cpu = rng.standard_normal(shape).astype(np.float16)
    z_expected = (x_cpu.astype(np.float32) + y_cpu.astype(np.float32)).astype(np.float16)

    print(f"Model: {model_path}")
    print(f"Shape: {shape}, dtype: float16")

    # 构造 NPU 输入并执行模型推理。
    npu_config = tf.ConfigProto()
    npu_config.gpu_options.allow_growth = True

    with tf.Session(config=npu_config) as sess:
        x_npu = tf.constant(x_cpu.reshape(1, *shape), dtype=tf.float16)
        y_npu = tf.constant(y_cpu.reshape(1, *shape), dtype=tf.float16)
        z_npu = sess.run(npu_ops.Infer(model_path, inputs=[x_npu, y_npu], outputs=["z"]))

    z_actual = np.array(z_npu, dtype=np.float16).reshape(shape)
    if not np.allclose(z_actual.astype(np.float32), z_expected.astype(np.float32), rtol=args.rtol, atol=args.atol):
        max_diff = float(np.max(np.abs(z_actual.astype(np.float32) - z_expected.astype(np.float32)))
        print(f"FAIL: max abs diff = {max_diff}", file=sys.stderr)
        return 1

    print("PASS: add_custom output matches CPU reference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
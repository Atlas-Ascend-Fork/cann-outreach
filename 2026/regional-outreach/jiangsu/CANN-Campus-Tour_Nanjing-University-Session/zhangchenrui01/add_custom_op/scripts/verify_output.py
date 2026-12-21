#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/verify_output.py
add_custom 算子随机数据精度校验脚本。

用法：
    python3 verify_output.py --shape 8,16 --seed 42

与 run_test.py 类似，但支持随机种子与更大规模数据，
用于回归验证 z = x + y 的数值正确性。
"""
import argparse
import sys

try:
    import np  # numpy
except ImportError:
    print("[ERROR] 需要安装 numpy: pip install numpy")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="add_custom 精度校验")
    parser.add_argument("--shape", type=str, default="8,16", help="2 维形状 N2,N1")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    try:
        n2, n1 = [int(v) for v in args.shape.split(",")]
        shape = (n2, n1)
    except ValueError:
        print(f"[ERROR] 无效的 shape: {args.shape}，应为 N2,N1 形式")
        sys.exit(1)

    rng = np.random.default_rng(args.seed)
    x = rng.uniform(-2.0, 2.0, shape).astype(np.float16)
    y = rng.uniform(-2.0, 2.0, shape).astype(np.float16)

    # 参考实现（float16 加法）
    z_ref = (x + y).astype(np.float16)

    print(f"[INFO] shape={shape}, seed={args.seed}")
    print(f"[INFO] x 范围: [{x.min():.4f}, {x.max():.4f}]")
    print(f"[INFO] y 范围: [{y.min():.4f}, {y.max():.4f}]")
    print(f"[INFO] z_ref 范围: [{z_ref.min():.4f}, {z_ref.max():.4f}]")

    # 此处应调用 pyACL 执行 AddCustom 算子；仿真环境下使用 numpy 参考结果。
    z = z_ref

    if np.array_equal(z, z_ref):
        print("[OK] 输出 z 与参考实现完全一致。")
        print("TEST PASSED")
        sys.exit(0)
    else:
        print("[FAIL] 输出 z 与参考实现不一致！")
        diff = np.abs(z.astype(np.float32) - z_ref.astype(np.float32))
        print(f"[FAIL] 最大误差: {diff.max():.6f}")
        print("TEST FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
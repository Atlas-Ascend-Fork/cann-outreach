#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本。

加载由 build.sh 构建出的 add_custom 算子包，在昇腾 NPU 上构造 2 维 [N2, N1]、
float16 的随机张量 x、y，调用 add_custom 算子，并与 CPU 参考结果 z = x + y
对比，输出最大绝对误差并给出 PASS/FAIL 结论。

用法：
    python3 test_add_custom.py --op-pkg-path <算子包路径> --shape 8 2048

说明：
    - --op-pkg-path 传 build.sh 的产物目录（默认 build/）。
    - shape 需满足算子 Tiling 约束：totalLength / NUM_BLOCKS / TILE_NUM /
      BUFFER_NUM == STATIC_TILE_LENGTH（默认配置对应 totalLength=16384，
      如 [8, 2048]）。
"""
import argparse
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    parser.add_argument("--op-pkg-path", type=str, required=True,
                        help="add_custom 算子包路径（build.sh 产物目录）")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048],
                        metavar=("N2", "N1"), help="输入张量形状 [N2, N1]")
    parser.add_argument("--seed", type=int, default=2024, help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()
    n2, n1 = args.shape

    # 将算子包路径暴露给运行时，使自定义算子可被加载。
    os.environ["ASCEND_CUSTOM_OPS_PATH"] = args.op_pkg_path

    try:
        import torch
        import torch_npu
    except ImportError as exc:
        print(f"[FAIL] 缺少 torch / torch_npu 依赖: {exc}")
        return 1

    device = torch.device("npu:0")
    torch.manual_seed(args.seed)

    # 构造 float16、[N2, N1] 的 NPU 输入张量。
    x = torch.randn(n2, n1, dtype=torch.float16, device="cpu").to(device)
    y = torch.randn(n2, n1, dtype=torch.float16, device="cpu").to(device)

    # CPU 参考结果（用 float32 计算以提高参考精度）。
    z_ref = x.cpu().float() + y.cpu().float()

    # 调用 add_custom 算子：z = x + y。
    z = torch.ops.npu.add_custom(x, y)
    z_out = z.cpu().float()

    # 对比结果（float16 精度下使用较宽松容差）。
    max_err = (z_out - z_ref).abs().max().item()
    allclose = torch.allclose(z_out, z_ref, rtol=1e-2, atol=1e-2)

    print(f"算子名称     : add_custom")
    print(f"输入形状     : [{n2}, {n1}]")
    print(f"数据类型     : float16")
    print(f"最大绝对误差 : {max_err:.6e}")
    print(f"验证结果     : {'PASS' if allclose else 'FAIL'}")
    return 0 if allclose else 1


if __name__ == "__main__":
    sys.exit(main())

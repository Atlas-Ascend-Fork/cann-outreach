#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

加载 build.sh 编译生成的算子 .so, 在 NPU 上执行 add_custom,
并与 PyTorch 参考实现 (x + y) 对比, 验证 z = x + y 的正确性。

用法:
    python3 scripts/run_test.py --op_path build/libadd_custom.so --shape 256,256
    python3 scripts/run_test.py --op_path build/libadd_custom.so --shape 64,128 --seed 42

说明:
    - 输入/输出均为 float16, 2 维 [N2, N1], ND 格式;
    - 结果使用 torch.allclose 判定 (float16 精度下设置合理容差);
    - 退出码 0 表示验证通过, 1 表示验证失败。
"""

import argparse
import sys

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    parser.add_argument(
        "--op_path",
        default="build/libadd_custom.so",
        help="编译生成的算子 .so 文件路径 (默认 build/libadd_custom.so)",
    )
    parser.add_argument(
        "--shape",
        default="256,256",
        help="输入张量 2 维 shape, 逗号分隔, 例如 256,256 (默认 256,256)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="随机数种子 (默认 0)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 解析 shape
    try:
        n2, n1 = (int(v) for v in args.shape.split(","))
    except ValueError:
        print(f"[ERROR] --shape 格式错误: {args.shape}, 应为 'N2,N1'")
        sys.exit(1)
    if n2 <= 0 or n1 <= 0:
        print(f"[ERROR] shape 必须为正整数: [{n2}, {n1}]")
        sys.exit(1)

    print(f"[INFO] 算子 .so 路径 : {args.op_path}")
    print(f"[INFO] 输入 shape    : [{n2}, {n1}]")
    print(f"[INFO] 数据类型      : float16 (ND)")

    # 检查 NPU 是否可用
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        print("[ERROR] 未检测到可用的 NPU 设备, 请确认已安装 torch_npu 并配置好环境。")
        sys.exit(1)

    # 加载算子
    try:
        torch.ops.load_library(args.op_path)
        print("[INFO] 算子 .so 加载成功。")
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 加载算子 .so 失败: {exc}")
        sys.exit(1)

    # 构造输入
    torch.manual_seed(args.seed)
    x = torch.randn(n2, n1, dtype=torch.float16).to("npu")
    y = torch.randn(n2, n1, dtype=torch.float16).to("npu")

    # 调用 add_custom 算子
    z = torch.ops.add_custom.add_custom(x, y)

    # 参考实现
    ref = x + y

    # 形状 / 类型 / 设备校验
    assert z.shape == x.shape, f"输出 shape 不一致: {z.shape} != {x.shape}"
    assert z.dtype == torch.float16, f"输出 dtype 不一致: {z.dtype}"

    # 数值校验 (float16 精度, 设置合理容差)
    rtol, atol = 1e-2, 1e-2
    passed = torch.allclose(z, ref, rtol=rtol, atol=atol)
    max_err = (z - ref).abs().max().item()
    mean_err = (z - ref).abs().mean().item()

    print(f"[INFO] 最大绝对误差  : {max_err:.6f}")
    print(f"[INFO] 平均绝对误差  : {mean_err:.6f}")
    print(f"[INFO] 容差 (rtol,atol): ({rtol}, {atol})")

    if passed:
        print("[PASS] add_custom 验证通过: z = x + y 结果正确。")
        sys.exit(0)
    else:
        print("[FAIL] add_custom 验证失败: 结果与参考实现不一致。")
        sys.exit(1)


if __name__ == "__main__":
    main()

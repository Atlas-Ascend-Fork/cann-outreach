#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子验证脚本。

流程:
  1. 读取（或由 gen_data.py 生成的）输入 x / y；
  2. 计算 numpy 参考结果 z_ref = x + y（float32 域计算后转回 float16）；
  3. 通过 msop 接口调用 add_custom 算子得到 z_op（要求算子已编译并注册到
     当前 CANN 环境）；
  4. 逐元素比对 z_op 与 z_ref，全部在容差内输出 PASS，否则输出 FAIL 及
     最大误差位置。

用法:
    python3 scripts/run_test.py --shape 1024 1024 --data ./test_data

说明:
  - 默认使用 msop 接口（msop.add_custom(x, y)）。若使用 ACL 组图方式验证，
    可在 run_op_acl() 中扩展：构建含 AddCustom 节点的图、aclmdl 编译执行，
    比对逻辑不变。
"""
import argparse
import os
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 算子验证")
    parser.add_argument("--shape", nargs=2, type=int, default=[1024, 1024],
                        metavar=("N2", "N1"),
                        help="输入张量形状 [N2, N1]（默认 1024 1024）")
    parser.add_argument("--data", type=str, default="./test_data",
                        help="x.npy / y.npy 所在目录（默认 ./test_data）")
    parser.add_argument("--rtol", type=float, default=1e-2,
                        help="相对容差（默认 1e-2）")
    parser.add_argument("--atol", type=float, default=1e-2,
                        help="绝对容差（默认 1e-2）")
    return parser.parse_args()


def load_inputs(args):
    """读取输入数据；文件不存在时提示先运行 gen_data.py。"""
    x_path = os.path.join(args.data, "x.npy")
    y_path = os.path.join(args.data, "y.npy")
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        print(f"[ERROR] 缺少输入数据: {x_path} / {y_path}。"
              f"请先执行: python3 scripts/gen_data.py --shape {args.shape[0]} "
              f"{args.shape[1]} --outdir {args.data}")
        sys.exit(1)
    x = np.load(x_path)
    y = np.load(y_path)
    if x.shape != y.shape:
        print(f"[ERROR] x 与 y 形状不一致: {x.shape} vs {y.shape}")
        sys.exit(1)
    if x.shape != tuple(args.shape):
        print(f"[WARN] 实际数据形状 {x.shape} 与 --shape {tuple(args.shape)} 不一致，"
              f"以数据为准。")
    return x.astype(np.float16), y.astype(np.float16)


def run_op_msop(x, y):
    """通过 msop 接口调用 add_custom 算子。

    要求: 算子已按 README 第 4 节编译，并注册到当前 CANN 环境
    （op_info 已生成，PYTHONPATH / CANN 环境已配置）。
    """
    try:
        import msop
    except ImportError:
        print("[ERROR] 未找到 msop 接口。请确认已安装 CANN Python 接口并加载环境"
              "（source set_env.sh）。")
        sys.exit(1)

    if not hasattr(msop, "add_custom"):
        print("[ERROR] 当前 CANN 环境中未注册 add_custom 算子，"
              "请先完成算子编译与 op_info 注册。")
        sys.exit(1)

    dev_x = msop.Tensor(x)
    dev_y = msop.Tensor(y)
    dev_z = msop.add_custom(dev_x, dev_y)
    return dev_z.asnumpy()


def run_op_acl(x, y):
    """ACL 组图方式验证（扩展点）。

    需要基于 AscendCL 构建包含 AddCustom 节点的图并执行，此处留作扩展：
      1. aclInit / 创建 device/stream/context；
      2. aclmdl 构建图：AddCustom(x, y) -> z；
      3. 编译执行后将 z 拷回 host 并 asarray。
    比对逻辑与 run_op_msop 保持一致。
    """
    print("[ERROR] 当前脚本默认走 msop 接口，ACL 组图方式请扩展 run_op_acl()。")
    sys.exit(1)


def main():
    args = parse_args()
    x, y = load_inputs(args)

    # 参考结果：float32 域求和后转回 float16，避免 float16 舍入放大误差
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    # 算子输出
    z_op = run_op_msop(x, y).astype(np.float16)

    if z_op.shape != z_ref.shape:
        print(f"[FAIL] 输出形状不一致: op={z_op.shape} ref={z_ref.shape}")
        sys.exit(1)

    diff = np.abs(z_op.astype(np.float32) - z_ref.astype(np.float32))
    max_diff = float(diff.max())
    idx = np.unravel_index(int(diff.argmax()), diff.shape)

    ok = bool(np.allclose(z_op, z_ref, rtol=args.rtol, atol=args.atol,
                          equal_nan=True))
    print(f"[INFO] shape={z_ref.shape}  dtype=float16  max_diff={max_diff:.6f}")
    if ok:
        print("[PASS] add_custom 验证通过。")
    else:
        print(f"[FAIL] add_custom 验证失败，max_diff={max_diff:.6f} @ {idx} "
              f"(rtol={args.rtol}, atol={args.atol})")
        sys.exit(1)


if __name__ == "__main__":
    main()

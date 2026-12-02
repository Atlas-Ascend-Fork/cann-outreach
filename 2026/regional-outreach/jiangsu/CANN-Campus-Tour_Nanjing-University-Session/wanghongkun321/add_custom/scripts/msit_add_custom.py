#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子 NPU 模式验证脚本（基于 msit 单算子调用）

前置条件:
    1. 已安装 CANN 工具包与 MindStudio Insight（pip install msit）
    2. 已通过 build.sh 编译并安装算子包到
       $ASCEND_CUSTOM_OPP_PATH/vendors/add_custom
    3. 运行环境已导出 ASCEND_CUSTOM_OPP_PATH（build.sh 会打印其取值）
    4. 真实昇腾 NPU 设备（如 Atlas 800I A2 / 910B 系列）

用法:
    python3 scripts/msit_add_custom.py --input_shape 2048,1024 \
        --soc_version Ascend910B --device_id 0 --output_path scripts/data

流程:
    1. 随机生成 float16 输入 x、y，保存 x.bin / y.bin
    2. numpy 计算黄金结果，保存 z_golden.bin
    3. 通过 msit 单算子调用接口在 NPU 上执行 add_custom 算子，保存 npu_z.bin
    4. 比对 npu_z.bin 与 z_golden.bin，打印 PASS / FAIL
"""
import argparse
import os
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="AddCustom 算子 NPU 验证")
    parser.add_argument("--input_shape", type=str, default="2048,1024",
                        help="输入张量 shape（2 维 [N2,N1]，逗号分隔），默认 2048,1024")
    parser.add_argument("--device_id", type=int, default=0, help="NPU 设备 ID，默认 0")
    parser.add_argument("--soc_version", type=str, default="Ascend910B",
                        help="芯片型号（msit 侧写法，如 Ascend910B），默认 Ascend910B")
    parser.add_argument("--output_path", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
                        help="数据输出目录，默认 scripts/data")
    return parser.parse_args()


def gen_data(shape, output_path):
    """生成 float16 输入数据与 numpy 黄金结果"""
    np.random.seed(1234)
    x = np.random.uniform(-1.0, 1.0, size=shape).astype(np.float16)
    y = np.random.uniform(-1.0, 1.0, size=shape).astype(np.float16)
    z_golden = (x + y).astype(np.float16)

    os.makedirs(output_path, exist_ok=True)
    x.tofile(os.path.join(output_path, "x.bin"))
    y.tofile(os.path.join(output_path, "y.bin"))
    z_golden.tofile(os.path.join(output_path, "z_golden.bin"))
    return x, y, z_golden


def run_add_custom(x, y, args):
    """通过 msit 在 NPU 上调用 add_custom 算子，返回 numpy 结果"""
    import msit
    from msit import Tensor, context, ops

    # 设置运行环境：PyNative 单算子模式 + Ascend 设备
    pynative_mode = getattr(msit, "PYNATIVE_MODE", 1)  # 1 = PyNative 模式
    context.set_context(mode=pynative_mode, device_target="Ascend",
                        device_id=args.device_id)
    context.set_context(soc_version=args.soc_version)

    x_tensor = Tensor(x)
    y_tensor = Tensor(y)

    # 自定义算子调用入口：要求算子包已通过 build.sh 安装，
    # 且环境变量 ASCEND_CUSTOM_OPP_PATH 已导出
    op_fn = getattr(ops, "add_custom", None)
    if op_fn is None:
        op_fn = getattr(ops, "AddCustom", None)
    if op_fn is None:
        raise RuntimeError(
            "msit.ops 中未找到 add_custom/AddCustom 算子：请确认已执行 bash build.sh "
            "编译安装算子包，并已 export ASCEND_CUSTOM_OPP_PATH=<算子包安装路径>")
    z_tensor = op_fn(x_tensor, y_tensor)
    return z_tensor.asnumpy()


def main():
    args = parse_args()
    shape = tuple(int(v) for v in args.input_shape.split(",") if v.strip())
    if len(shape) != 2:
        print("[ERROR] input_shape 必须为 2 维，例如 2048,1024")
        sys.exit(1)
    total = int(np.prod(shape))
    if total % 16 != 0:
        print("[ERROR] 元素总数 %d 必须为 16 的倍数（32 字节对齐）" % total)
        sys.exit(1)

    print("== [1/3] 生成测试数据 shape=%s dtype=float16 ==" % (shape,))
    x, y, z_golden = gen_data(shape, args.output_path)

    print("== [2/3] NPU 上调用 add_custom 算子 ==")
    z_npu = run_add_custom(x, y, args)
    npu_out_path = os.path.join(args.output_path, "npu_z.bin")
    z_npu.astype(np.float16).tofile(npu_out_path)
    print("NPU 输出已保存: %s" % npu_out_path)

    print("== [3/3] 结果比对 ==")
    actual = z_npu.astype(np.float32)
    golden = z_golden.astype(np.float32)
    max_abs_diff = float(np.abs(actual - golden).max())
    ok = bool(np.allclose(actual, golden, atol=1e-3, rtol=1e-3))
    print("最大绝对误差 : %.6f" % max_abs_diff)
    if ok:
        print("[PASS] add_custom NPU 验证通过")
        sys.exit(0)
    print("[FAIL] add_custom NPU 验证失败")
    sys.exit(1)


if __name__ == "__main__":
    main()

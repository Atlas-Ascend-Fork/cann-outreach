#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_add_custom.py - add_custom 算子 Device 端验证脚本

验证目标:
    z = x + y，x / y / z 均为 2 维 float16 张量（ND 格式）

使用前提:
    1. 已完成算子编译并部署（见 README.md「编译与部署」章节）；
    2. 运行环境已安装 PyTorch + torch_npu（与 CANN 版本匹配）；
    3. 在装有昇腾 AI 处理器的服务器上执行。

用法:
    python3 scripts/test_add_custom.py
    python3 scripts/test_add_custom.py --shape 32,1024 --shape 2,8192
    python3 scripts/test_add_custom.py --lib-dir <自定义算子.so目录>   # 可选，加载算子动态库
"""

import argparse
import ctypes
import os
import sys

import torch

try:
    from torch_npu import npu  # noqa: F401
except ImportError:
    print("未找到 torch_npu，请先安装与 CANN 版本匹配的 torch_npu")
    sys.exit(1)


def load_custom_op_lib(lib_dir):
    """加载算子构建产出的自定义算子动态库，使 add_custom 算子可用"""
    if not os.path.isdir(lib_dir):
        raise FileNotFoundError("算子库目录不存在: {}".format(lib_dir))
    loaded = False
    for name in sorted(os.listdir(lib_dir)):
        if name.startswith("lib") and name.endswith(".so"):
            so_path = os.path.join(lib_dir, name)
            ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            print("loaded: {}".format(so_path))
            loaded = True
    if not loaded:
        print("警告: 目录 {} 下未找到 .so 文件".format(lib_dir))


def run_case(shape, atol=1e-2, rtol=1e-2):
    """执行单个验证用例，返回 (是否通过, 详细信息)"""
    npu.set_device(0)
    x = torch.randn(shape, dtype=torch.float16).npu()
    y = torch.randn(shape, dtype=torch.float16).npu()

    # 调用自定义算子
    z = torch.ops.add_custom(x, y)

    # CPU 参考值（float32 精度累加）
    z_ref = x.cpu().to(torch.float32) + y.cpu().to(torch.float32)
    z_out = z.cpu().to(torch.float32)

    is_pass = bool(torch.allclose(z_out, z_ref, atol=atol, rtol=rtol))
    max_err = (z_out - z_ref).abs().max().item()
    return is_pass, "shape={} max_err={:.6f}".format(list(shape), max_err)


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子验证")
    parser.add_argument("--shape", action="append", default=["32,1024", "2,8192"],
                        help="测试 Shape（2 维），可多次指定，例如 --shape 32,1024")
    parser.add_argument("--lib-dir", default=None,
                        help="自定义算子 .so 所在目录（可选，指定后加载其中所有 .so）")
    args = parser.parse_args()

    if args.lib_dir is not None:
        load_custom_op_lib(args.lib_dir)

    shapes = []
    for s in args.shape:
        parts = [int(p) for p in s.split(",")]
        if len(parts) != 2:
            parser.error("shape 必须为 2 维: {}".format(s))
        shapes.append(tuple(parts))

    all_pass = True
    for shape in shapes:
        ok, detail = run_case(shape)
        all_pass = all_pass and ok
        print("[{}] {}".format("PASS" if ok else "FAIL", detail))

    print("result: {}".format("ALL PASS" if all_pass else "SOME FAILED"))
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()

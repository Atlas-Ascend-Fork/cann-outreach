#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子数值验证脚本
==========================

功能：
    在 NPU 上运行 add_custom 算子（z = x + y，float16，2D [N2, N1]，ND 格式），
    与 CPU 参考结果逐元素比对，打印最大绝对误差并给出通过/失败结论。

依赖：
    - CANN（已 source set_env.sh）
    - torch + torch_npu（Ascend 版 PyTorch）
    - add_custom 算子已通过 build.sh 构建并完成注册（见 README「验证方法」）

用法：
    python3 scripts/test_add_custom.py [--arch ascend910b] [--shape N2,N1] [--seed 42]

说明：
    算子注册方式（按 CANN 版本二选一，详见 README「验证方法」）：
      1) 设置环境变量 ASCEND_CUSTOM_OPS_PATH 指向 build/out，使运行时加载自定义算子；
      2) 或在框架侧显式注册后，以 torch_npu.npu.add_custom 调用。
    本脚本默认尝试 torch_npu.npu.add_custom；若当前环境未注册，
    将打印注册指引并以非零码退出（构建与注册是验证的前置条件）。
"""
import argparse
import os
import sys

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="AddCustom 算子数值验证")
    parser.add_argument("--arch", default="ascend910b", help="目标架构（仅用于日志）")
    parser.add_argument("--shape", default="1024,2048", help="2D 形状 N2,N1（默认 1024,2048）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    return parser.parse_args()


def main():
    args = parse_args()
    n2, n1 = (int(v) for v in args.shape.split(","))
    shape = (n2, n1)
    print(f"[test] 架构: {args.arch}  形状: {shape}  数据类型: float16  格式: ND")

    # 导入框架（Ascend 版 PyTorch）
    try:
        import torch
        import torch_npu
    except Exception as exc:  # noqa: BLE001
        print(f"[test][ERROR] 未安装 torch / torch_npu，无法运行 NPU 验证：{exc}")
        print("[test] 请先安装 Ascend 版 PyTorch 并 source CANN set_env.sh 后重试。")
        return 2

    # 将构建产物目录加入自定义算子搜索路径
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build", "out"))
    env_path = os.environ.get("ASCEND_CUSTOM_OPS_PATH", "")
    if os.pathsep + out_dir + os.pathsep not in os.pathsep + env_path + os.pathsep:
        os.environ["ASCEND_CUSTOM_OPS_PATH"] = (out_dir + os.pathsep + env_path).strip(os.pathsep)

    # 构造输入（float16，2D，ND）
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x_np = np.random.randn(*shape).astype(np.float16)
    y_np = np.random.randn(*shape).astype(np.float16)

    x = torch.from_numpy(x_np).npu()
    y = torch.from_numpy(y_np).npu()

    # CPU 参考结果
    ref = x_np.astype(np.float32) + y_np.astype(np.float32)

    # 调用自定义算子
    add_op = getattr(torch_npu.npu, "add_custom", None)
    if add_op is None:
        print("[test][ERROR] 当前环境未注册 add_custom 算子。")
        print("[test] 请确认 build/out 已构建，并按 README「验证方法」完成算子注册后重试。")
        return 3

    z = add_op(x, y)
    z_np = z.cpu().numpy().astype(np.float32)

    # 逐元素比对（float16 量级下采用相对宽松的绝对容差）
    diff = np.abs(z_np - ref)
    max_diff = float(diff.max())
    tol = 2e-2
    passed = max_diff <= tol
    print(f"[test] 最大绝对误差: {max_diff:.6f}（容差 {tol:g}）")
    print(f"[test] 结果: {'通过' if passed else '失败'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

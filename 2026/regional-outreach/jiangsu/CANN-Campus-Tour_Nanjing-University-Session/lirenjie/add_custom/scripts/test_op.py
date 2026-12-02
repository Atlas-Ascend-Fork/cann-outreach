#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子功能测试脚本 (验证脚本)

功能: 构造 float16 输入张量 x、y, 调用自定义算子 add_custom 计算 z = x + y,
与 CPU 参考结果比对, 校验数值正确性。

前置条件:
  1. 已执行 ./build.sh, 生成 build/output/add_custom.o 与
     build/output/libadd_custom_tiling.so
  2. 环境已安装 CANN、torch、torch_npu, 并已执行 set_env.bash
     (同时建议执行 torch_npu 对应的 torch 环境激活)

用法:
  python scripts/test_op.py
"""

import os
import sys

import torch
import torch_npu

# ---------------------------------------------------------------------------
# 路径与算子配置 (按实际环境调整)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNEL_PATH = os.path.join(PROJECT_ROOT, "build", "output", "add_custom.o")
HOST_LIB_PATH = os.path.join(PROJECT_ROOT, "build", "output", "libadd_custom_tiling.so")
OP_NAME = "add_custom"

# 2 维 shape [N2, N1]; 约束: 总元素数为 16 的整数倍 (32 字节拷贝对齐)
SHAPE = (64, 128)

# float16 数值比对容差
RTOL = 1e-2
ATOL = 1e-2


def load_custom_op():
    """注册 add_custom 自定义算子 (kernel 目标文件 + host 侧 tiling 库)."""
    if not os.path.exists(KERNEL_PATH):
        print(f"[ERROR] 找不到 kernel 产物: {KERNEL_PATH}, 请先执行 ./build.sh")
        sys.exit(1)
    if not os.path.exists(HOST_LIB_PATH):
        print(f"[ERROR] 找不到 host tiling 库: {HOST_LIB_PATH}, 请先执行 ./build.sh")
        sys.exit(1)

    # 预加载 host 侧 tiling 库, 算子框架在构建时自动调用其中的 tiling 计算接口
    os.environ["LD_PRELOAD"] = HOST_LIB_PATH + (
        ":" + os.environ["LD_PRELOAD"] if os.environ.get("LD_PRELOAD") else ""
    )
    # 注册自定义算子 kernel; 注册后可通过 torch_npu.npu.<op_name> 调用
    torch_npu.npu.build_custom_kernel(OP_NAME, KERNEL_PATH)
    print(f"[INFO] 已注册自定义算子: {OP_NAME}")


def main():
    load_custom_op()

    device = torch.device("npu:0")
    # 若当前 eager 模式不支持自定义算子调度, 可切换图模式:
    # torch_npu.npu.set_compile_mode(jit_compile=False)

    x = torch.randn(*SHAPE, dtype=torch.float16).to(device)
    y = torch.randn(*SHAPE, dtype=torch.float16).to(device)

    # 调用自定义算子: z = x + y
    z = torch_npu.npu.add_custom(x, y)
    torch.npu.synchronize()

    # CPU 参考结果
    ref = (x.cpu().float() + y.cpu().float())
    z_cpu = z.cpu().float()

    max_abs_err = (z_cpu - ref).abs().max().item()
    ref_max = ref.abs().max().item()
    rel_err = max_abs_err / ref_max if ref_max > 0 else max_abs_err

    print(f"[INFO] shape          = {list(SHAPE)}")
    print(f"[INFO] max_abs_error  = {max_abs_err:.6f}")
    print(f"[INFO] max_rel_error  = {rel_err:.6f}")

    if torch.allclose(z_cpu, ref, rtol=RTOL, atol=ATOL):
        print("[PASS] add_custom 测试通过: z = x + y 结果与参考实现一致")
    else:
        print(f"[FAIL] add_custom 测试失败: 超出容差 (rtol={RTOL}, atol={ATOL})")
        sys.exit(1)


if __name__ == "__main__":
    main()

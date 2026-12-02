#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddCustom 算子验证脚本
======================

验证 add_custom 算子逐元素加法结果 z = x + y：
1. 生成随机 2 维 [N2, N1] float16 输入 x、y；
2. 在 NPU 上运行 add_custom 算子；
3. 将 NPU 输出与 CPU（numpy）参考结果在 float16 容差下比对，输出 PASS / FAIL。

前置条件
--------
- 算子已通过 build.sh 编译并部署到运行环境；
- 运行环境已安装 torch、torch_npu（或其他已注册该算子的框架）。

用法
----
    python scripts/test_add_custom.py

说明
----
- 不同框架接入自定义算子的调用方式不同，本脚本以 torch_npu 为示例封装在
  run_on_npu() 中；若使用其他集成方式，仅需替换该函数实现。
- 当运行环境缺少 torch / torch_npu 时，脚本会打印参考结果并跳过 NPU 比对，
  便于在无卡环境下先验证输入 / 参考数据流程。
"""

import sys

import numpy as np


def make_inputs(n2=64, n1=128, seed=0):
    """生成 2 维 [n2, n1] float16 随机输入 x、y 及 numpy 参考结果 z_ref。"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n2, n1)).astype(np.float16)
    y = rng.standard_normal((n2, n1)).astype(np.float16)
    # 在 float32 下求和再转回 float16，作为参考结果
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    return x, y, z_ref


def run_on_npu(x, y):
    """在 NPU 上运行 add_custom 算子，返回结果 numpy 数组。

    以 torch_npu 为示例：
    - 若算子已注册为 torch_npu.npu_add_custom，则直接调用；
    - 否则尝试 torch.ops 命名空间方式（请根据实际注册的命名空间调整）。
    框架不可用时返回 None，表示跳过 NPU 验证。
    """
    try:
        import torch
        import torch_npu
    except ImportError as exc:  # 无框架环境
        print(f"[SKIP] 未检测到 torch / torch_npu，跳过 NPU 验证: {exc}")
        return None

    x_t = torch.from_numpy(x).npu()
    y_t = torch.from_numpy(y).npu()

    if hasattr(torch_npu, "npu_add_custom"):
        z_t = torch_npu.npu_add_custom(x_t, y_t)
    else:
        # 若通过 torch.ops 注册，请调整命名空间（如 torch.ops.npu.add_custom）
        z_t = torch.ops.npu.add_custom(x_t, y_t)

    torch.npu.synchronize()
    return z_t.cpu().numpy()


def compare(z_npu, z_ref, atol=1e-2, rtol=1e-2):
    """比对 NPU 结果与参考结果（float16 下使用容差）。返回 (是否通过, 最大绝对误差)。"""
    max_err = float(np.max(np.abs(z_npu.astype(np.float32) - z_ref.astype(np.float32))))
    ok = bool(np.allclose(z_npu, z_ref, atol=atol, rtol=rtol))
    return ok, max_err


def main():
    x, y, z_ref = make_inputs()
    print(f"输入: shape={x.shape}, dtype={x.dtype}, format=ND")
    print(f"参考结果 (CPU) 已计算, z.shape={z_ref.shape}")

    z_npu = run_on_npu(x, y)
    if z_npu is None:
        print("[INFO] 已跳过 NPU 比对；请在目标昇腾环境部署算子后重新运行本脚本。")
        return 0

    ok, max_err = compare(z_npu, z_ref)
    print(f"NPU 结果: 最大绝对误差 = {max_err:.6f}")
    if ok:
        print("[PASS] add_custom 验证通过 (z = x + y)")
        return 0

    print("[FAIL] add_custom 验证未通过，请检查算子实现与部署。")
    return 1


if __name__ == "__main__":
    sys.exit(main())

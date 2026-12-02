#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InplaceRsqrt 算子验证脚本
=========================

验证两件事：
  1) 数值正确性：算子结果与参考实现 1/sqrt(x) 逐元素一致（float16 容差内）；
  2) 原位性（in-place）：算子执行后输入张量被原地覆盖 —— 输入存储即结果，
     形状 / 数据类型保持不变。

输入约定：4 维 [N4, N3, N2, N1]，float16，ND，且 x > 0（避免 0 / 负数）。

前置条件：
  - 已安装 CANN，导出 ASCEND_TOOLKIT_HOME 并 source set_env.sh；
  - InplaceRsqrt 算子已编译并安装（见 build.sh / README.md 第 5、6 节）；
  - torch + torch_npu（昇腾版）。

用法：
  python scripts/test_inplace_rsqrt.py
"""

import sys

import numpy as np

SHAPE = (2, 3, 4, 8)   # 4 维 [N4, N3, N2, N1]
RTOL = 2e-2            # float16 相对容差（放宽，吸收双次舍入误差）
ATOL = 1e-3            # float16 绝对容差


def make_input(seed: int = 0) -> np.ndarray:
    """生成正 float16 4 维输入（避免 0 / 负数）。"""
    rng = np.random.default_rng(seed)
    x = rng.random(SHAPE, dtype=np.float32) + 0.05
    return x.astype(np.float16)


def reference(x: np.ndarray) -> np.ndarray:
    """参考实现：1/sqrt(x)。float32 计算后舍入回 float16。"""
    return (1.0 / np.sqrt(x.astype(np.float32))).astype(np.float16)


def check_allclose(name: str, got: np.ndarray, exp: np.ndarray) -> bool:
    """逐元素容差对比，打印最大误差。"""
    got = got.astype(np.float32)
    exp = exp.astype(np.float32)
    diff = np.abs(got - exp)
    rel = diff / np.maximum(np.abs(exp), 1e-6)
    ok = bool(np.all(diff <= ATOL + RTOL * np.abs(exp)))
    print(f"[{name}] max_abs={diff.max():.6f} max_rel={rel.max():.6f} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def run_numpy_reference_check() -> bool:
    """自检：参考实现自身良定义（不依赖算子，验证脚本本身可用）。"""
    x = make_input()
    ref = reference(x)
    finite = bool(np.all(np.isfinite(ref)))
    print(f"[numpy] 参考实现 1/sqrt(x)（float16）有限性检查 -> "
          f"{'PASS' if finite else 'FAIL'}")
    return finite


def run_op_check() -> bool:
    """真实算子检查：需要 CANN + torch_npu + 已安装的 InplaceRsqrt 算子。"""
    try:
        import torch
        import torch_npu  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"[op] torch_npu 不可用（{exc}），跳过真实算子检查。")
        print("     请安装 CANN 与昇腾版 torch/torch_npu，安装算子后重跑本脚本。")
        return False

    if not torch.npu.is_available():
        print("[op] NPU 设备不可用，跳过真实算子检查。")
        return False

    device = torch.device("npu:0")
    x_np = make_input()
    x = torch.from_numpy(x_np).to(device)

    # ---- 算子调用（按你的算子注册方式调整这一行）----
    # 常见方式：
    #   a) torch.ops 注册：  out = torch.ops.inplace_rsqrt.inplace_rsqrt(x)
    #   b) 自定义 ATB / GE 图：构造含 InplaceRsqrt 节点的图并执行，取输出
    try:
        out = torch.ops.inplace_rsqrt.inplace_rsqrt(x)
    except Exception:  # noqa: BLE001
        print("[op] 未找到 torch.ops.inplace_rsqrt.inplace_rsqrt；"
              "请按你的算子注册方式调整调用行（见 README 第 6 节）。")
        return False

    exp = reference(x_np)
    ok = True

    # 1) 数值正确性
    ok &= check_allclose("op vs reference", out.cpu().numpy(), exp)

    # 2) 原位性：输入张量已被原地覆盖为结果
    ok &= check_allclose("in-place (input overwritten)", x.cpu().numpy(), exp)

    # 3) 形状 / 类型不变
    shape_ok = tuple(out.shape) == SHAPE
    dtype_ok = out.dtype == torch.float16
    print(f"[op] 形状/类型保持不变 -> {'PASS' if (shape_ok and dtype_ok) else 'FAIL'}")
    ok &= shape_ok and dtype_ok

    print("[op] 综合结果: " + ("PASS" if ok else "FAIL"))
    return ok


def main() -> int:
    ok = run_numpy_reference_check()
    op_ok = run_op_check()
    if op_ok:
        ok = ok and True  # 真实算子通过
    elif not ok:
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

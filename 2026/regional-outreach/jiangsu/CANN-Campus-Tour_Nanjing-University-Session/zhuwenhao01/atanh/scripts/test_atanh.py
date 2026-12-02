#!/usr/bin/env python3
# ============================================================================
# atanh 算子 —— 功能验证脚本
#
# 生成 4 维 ND float16 随机输入（值域限制在 (-1, 1) 内），
# 在 NPU 上运行 atanh 算子，并与 CPU 参考实现
#     atanh(x) = 0.5 * ln((1+x)/(1-x))
# 对比，输出最大/平均绝对误差并给出 PASS/FAIL 结论。
#
# 前置条件：
#   1. 已安装 CANN 且 NPU 设备可用（npu-smi 可见设备）
#   2. 已执行 source <ascend-toolkit>/set_env.sh
#   3. 已安装 torch + torch_npu（与 CANN 版本匹配）
#   4. 算子已通过 build.sh 构建并部署到 OPP 路径（或已注册）
#
# 用法：python3 scripts/test_atanh.py
# ============================================================================
import sys

import numpy as np


def reference_atanh(x: np.ndarray) -> np.ndarray:
    """CPU 参考实现：atanh(x) = 0.5 * ln((1+x)/(1-x))。"""
    x = np.clip(x, -0.9999, 0.9999).astype(np.float32)
    return (0.5 * np.log((1.0 + x) / (1.0 - x))).astype(np.float32)


def main() -> int:
    # 4 维 ND 形状 [N4, N3, N2, N1]
    shape = (1, 4, 32, 64)
    x_np = np.random.uniform(-0.99, 0.99, size=shape).astype(np.float16)
    expected = reference_atanh(x_np)

    # ---- 在 NPU 上运行算子（需要 torch_npu 环境） ----
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as exc:
        print(f"[SKIP] torch / torch_npu not available ({exc}). "
              "Install a matching version and re-run.")
        return 0

    torch_npu.npu.set_compile_mode(jit_compile=False)

    x_t = torch.from_numpy(x_np).to(torch.float16).npu()
    # 自定义算子注册名为 "Atanh"（kernel 名 atanh）；
    # 若通过 onnx/tbe 图方式调用，请替换为对应的算子调用方式。
    y_t = torch.ops.atanh(x_t)
    y_np = y_t.cpu().numpy().astype(np.float32)

    # ---- 误差统计 ----
    diff = np.abs(y_np - expected)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    print(f"input shape : {shape}  (float16, ND)")
    print(f"max abs err : {max_err:.6f}")
    print(f"mean abs err: {mean_err:.6f}")

    # float16 精度下，合理容差约为 1e-2
    tol = 1e-2
    if max_err <= tol:
        print(f"PASS: atanh output matches reference (max err <= {tol}).")
        return 0
    print(f"FAIL: atanh output mismatch (max err {max_err:.6f} > {tol}).")
    return 1


if __name__ == "__main__":
    sys.exit(main())

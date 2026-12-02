#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_add_custom.py
==================
add_custom 算子功能验证脚本

验证目标：
    构造随机 2 维 float16 输入 x、y（Shape [N2, N1]，ND 格式），
    在昇腾 NPU 上执行自定义算子 add_custom（z = x + y），
    并与 CPU 参考结果 (x + y) 逐元素对比，输出误差与 PASS/FAIL 结论。

前置条件：
    1. 已加载 CANN 环境： source ${ASCEND_HOME_PATH}/set_env.sh
    2. 算子已构建并安装（bash build.sh && cp -r build/pkg/add_custom $ASCEND_HOME_PATH/opp/vendors/）
    3. 已安装 torch + torch_npu（版本与 CANN 匹配），且已执行 torch.npu.is_available()

用法：
    python3 scripts/test_add_custom.py                 # 默认 shape 4x8
    python3 scripts/test_add_custom.py --shape 16,128  # 指定 shape [N2, N1]
    python3 scripts/test_add_custom.py --seed 42       # 指定随机种子
"""
import argparse
import sys

import numpy as np

# ---------------------------------------------------------------------------
# NPU 相关依赖（未安装时给出清晰报错，不影响脚本结构）
# ---------------------------------------------------------------------------
try:
    import torch
    import torch_npu  # noqa: F401  (加载 TorchNPU 插件)
    _HAS_NPU = torch.npu.is_available()
except Exception as exc:  # pragma: no cover - 依赖缺失场景
    _HAS_NPU = False
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def parse_shape(text):
    """解析 --shape 参数，如 '4,8' -> (4, 8)。"""
    parts = [int(p) for p in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("shape 必须为 2 维，如 '4,8'")
    return tuple(parts)


def build_inputs(shape, seed):
    """构造随机 float16 输入 x、y 及 CPU 参考结果。"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape).astype(np.float16)
    y = rng.standard_normal(shape).astype(np.float16)
    ref = (x + y).astype(np.float16)
    return x, y, ref


def run_on_npu(shape, seed):
    """在 NPU 上执行 add_custom，返回 (z, ref)。"""
    if not _HAS_NPU:
        raise RuntimeError(
            "NPU 不可用（torch.npu.is_available() 为 False）。\n"
            f"依赖导入异常: {_IMPORT_ERROR}\n"
            "请先 source CANN 环境并确认 torch/torch_npu 与硬件就绪。"
        )

    torch.npu.set_device(0)
    x_np, y_np, ref_np = build_inputs(shape, seed)

    x = torch.from_numpy(x_np).npu()
    y = torch.from_numpy(y_np).npu()

    # -------------------------------------------------------------------
    # 调用自定义算子 add_custom。
    # 方式一（推荐）：算子注册进 TorchNPU 后以算子名调用；
    # 方式二：通过 CANN GE/ACL 图方式调度（此处以方式一为主，
    #         若你的环境算子导出名不同，请修改下方调用行）。
    # -------------------------------------------------------------------
    z = torch_npu.npu_add_custom(x, y)

    z_np = z.cpu().numpy()
    return z_np, ref_np


def compare(z, ref, atol):
    """逐元素对比，返回 (max_abs_err, allclose)。"""
    diff = np.abs(z.astype(np.float32) - ref.astype(np.float32))
    max_err = float(diff.max()) if diff.size else 0.0
    ok = bool(np.allclose(z.astype(np.float32), ref.astype(np.float32), atol=atol))
    return max_err, ok


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子功能验证")
    parser.add_argument("--shape", type=parse_shape, default=(4, 8),
                        help="输入张量 Shape [N2, N1]，默认 4,8")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，默认 0")
    parser.add_argument("--atol", type=float, default=1e-2,
                        help="float16 逐元素对比容差，默认 1e-2")
    args = parser.parse_args()

    print(f"[test_add_custom] shape={args.shape}, seed={args.seed}, atol={args.atol}")

    # CPU 参考结果（始终可用，便于核对脚本本身逻辑）
    x_np, y_np, ref_np = build_inputs(args.shape, args.seed)
    print(f"[test_add_custom] 参考结果 z[0,:4] = {ref_np[0, :4]}")

    # NPU 执行 + 对比
    try:
        z_np, _ = run_on_npu(args.shape, args.seed)
    except RuntimeError as exc:
        print(f"[test_add_custom] SKIP: {exc}")
        print("[test_add_custom] 提示: NPU 不可用时本脚本跳过设备执行；"
              "CPU 参考值已打印，可用于离线核对。")
        return 0  # 环境不满足不算测试失败

    max_err, ok = compare(z_np, ref_np, args.atol)
    print(f"[test_add_custom] NPU 结果 z[0,:4] = {z_np[0, :4]}")
    print(f"[test_add_custom] 最大绝对误差 = {max_err:.6f}")
    print(f"[test_add_custom] 结论 = {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

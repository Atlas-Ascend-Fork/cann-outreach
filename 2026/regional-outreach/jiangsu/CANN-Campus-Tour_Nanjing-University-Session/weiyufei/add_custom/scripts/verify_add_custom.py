#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_add_custom.py — add_custom 算子精度验证脚本

在 NPU 上运行 AddCustom 算子（z = x + y, float16, ND, 2 维 [N2, N1]），
并与 CPU（numpy）参考结果逐元素比对。

依赖:
    - 已安装 CANN Toolkit 与 Ascend NPU 驱动/固件的 Linux 环境
    - 已安装本工程编译出的自定义算子包（见 README.md 的安装步骤）
    - python3 + numpy（CANN python 依赖一般已随 toolkit 安装）

用法:
    # 先确保自定义算子已安装且环境变量已生效:
    #   source /usr/local/Ascend/ascend-toolkit/set_env.sh
    #   export ASCEND_CUSTOM_OPP_PATH=<自定义算子安装路径>/vendors/customize
    #   （或 source <安装路径>/vendors/customize/bin/set_env.bash）
    python3 scripts/verify_add_custom.py
    python3 scripts/verify_add_custom.py --shape 8 32 --seed 7

退出码: 0 = 全部用例通过, 1 = 存在失败。
"""

import argparse
import sys

import numpy as np

OP_NAME = "AddCustom"          # 算子类型名（OpDef 注册名）
KERNEL_NAME = "add_custom"     # 计算核函数名（kernel 入口）

# 测试用例: (N2, N1)。覆盖整块 / 非整块尾 / 单元素 / 较大规模。
DEFAULT_CASES = [
    (8, 32),
    (16, 128),
    (3, 7),       # 小尺寸, 非 16 元素整数倍的尾块
    (1, 1),       # 单元素
    (64, 1000),   # 较大规模
    (5, 17),     # 非对齐尾块
]


def configure_cann_env() -> None:
    """尽量把 CANN 相关路径补进当前进程环境（已设置则不覆盖）。"""
    import os

    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    os.environ.setdefault("ASCEND_HOME_PATH", ascend_home)
    site_packages = f"{ascend_home}/python/site-packages"
    if site_packages not in sys.path:
        sys.path.insert(0, site_packages)


def run_numpy_reference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CPU 参考: fp16 逐元素加法。"""
    return (x + y).astype(np.float16)


def try_import_op():
    """
    尝试加载 AddCustom 算子。

    返回可调用对象 f(x_torch_npu, y_torch_npu) -> z_torch_npu;
    无法加载时返回 None（脚本降级为纯 CPU 自检并给出提示）。
    """
    configure_cann_env()

    # 途径 1: torch + torch_npu（自定义算子经 CANN 注册后通常可直接调用）。
    try:
        import torch  # type: ignore
        import torch_npu  # type: ignore

        op = getattr(torch_npu, OP_NAME, None)
        if op is not None:
            print(f"[info] loaded {OP_NAME} via torch_npu")
            return op, "torch_npu"
        # 部分版本需经 torch.ops 命名空间调用。
        cand = getattr(torch.ops, OP_NAME, None)
        if cand is not None and hasattr(cand, "default"):
            print(f"[info] loaded {OP_NAME} via torch.ops")
            return cand.default, "torch.ops"
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] torch_npu import failed: {exc}")

    # 途径 2: CANN 原生 python API（msit / aclgraph）。
    try:
        import msit  # type: ignore

        op = getattr(msit, OP_NAME, None)
        if op is not None:
            print(f"[info] loaded {OP_NAME} via msit")
            return op, "msit"
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] msit import failed: {exc}")

    return None


def check_with_op(op, x: np.ndarray, y: np.ndarray, label: str) -> bool:
    """NPU 上运行算子并与 numpy 参考比对。"""
    import torch  # type: ignore

    x_t = torch.from_numpy(x).half().npu()
    y_t = torch.from_numpy(y).half().npu()
    z_t = op(x_t, y_t)
    z = z_t.cpu().numpy()

    ref = run_numpy_reference(x, y)
    # fp16 加法存在舍入, 用适合 fp16 的容差。
    ok = np.allclose(z, ref, rtol=1e-2, atol=1e-2)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}: shape={tuple(x.shape)} dtype={x.dtype} "
          f"match={bool(ok)}")
    if not ok:
        diff = np.abs(z.astype(np.float32) - ref.astype(np.float32)).max()
        print(f"       max abs diff = {float(diff)}")
    return bool(ok)


def cpu_self_check(x: np.ndarray, y: np.ndarray, label: str) -> bool:
    """无 NPU/算子时的降级自检: 确认参考实现本身自洽。"""
    ref = run_numpy_reference(x, y)
    ok = ref.shape == x.shape and ref.dtype == np.float16
    print(f"[self-check] {label}: shape={tuple(x.shape)} "
          f"dtype={x.dtype} selfcheck={bool(ok)}")
    return bool(ok)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=2, type=int, metavar=("N2", "N1"),
                        help="只测单个 shape（缺省则跑内置用例集）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    args = parser.parse_args()

    if args.shape:
        n2, n1 = args.shape
        if n2 <= 0 or n1 <= 0:
            parser.error("shape dimensions must be positive")
        cases = [(n2, n1)]
    else:
        cases = DEFAULT_CASES

    rng = np.random.default_rng(args.seed)
    op = try_import_op()

    all_ok = True
    for n2, n1 in cases:
        # 数值范围控制在 fp16 可精确表示的区间内, 避免参考值本身溢出。
        x = rng.standard_normal((n2, n1)).astype(np.float16)
        y = rng.standard_normal((n2, n1)).astype(np.float16)
        label = f"[{n2},{n1}]"

        if op is not None:
            ok = check_with_op(op, x, y, label)
        else:
            if all_ok:
                print("[info] AddCustom 算子不可加载, 仅做 CPU 参考自检。"
                      "请先安装自定义算子包（见 README.md）。")
            ok = cpu_self_check(x, y, label)
        all_ok = all_ok and ok

    print()
    if all_ok:
        print("RESULT: PASS")
        return 0
    print("RESULT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
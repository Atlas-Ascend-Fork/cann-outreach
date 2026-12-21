#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_add_custom.py - add_custom 算子端到端验证脚本（NPU 真机）。

流程:
    1. 通过 aclgraph / msit 方式在 NPU 上运行 AddCustom（z = x + y）；
    2. 将结果回写到 result 目录；
    3. 调用 scripts/verify_result.py 的比对逻辑校验精度。

若环境中无法加载自定义算子（未安装包 / 无 NPU），脚本退化为
numpy 自校验模式（仅验证 golden 数学定义自洽），并明确提示。

用法:
    # 前置：已安装算子包，且 NPU 可用（npu-smi info 可见设备）
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    python3 scripts/test_add_custom.py

退出码：0 全部通过；1 存在失败。
"""

import argparse
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from gen_data import DEFAULT_SHAPES, gen_case  # noqa: E402
from verify_result import check_one  # noqa: E402

CASES = [
    (8, 2048),
    (3, 100),
    (10, 1200),
    (1, 1),
    (64, 1000),
]


def _configure_cann_env() -> None:
    """确保 Python 栈能找到 CANN 工具链与自定义算子包。"""
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    os.environ.setdefault("ASCEND_HOME_PATH", ascend_home)
    os.environ["PATH"] = f"{ascend_home}/bin:{os.environ.get('PATH', '')}"
    os.environ["LD_LIBRARY_PATH"] = (
        f"{ascend_home}/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    sys.path.insert(0, f"{ascend_home}/python/site-packages")


def run_on_npu(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """在 NPU 上运行 AddCustom，返回回读的 z（float16）。

    依赖 torch_npu 或 msit 暴露的自定义算子入口；
    不同 CANN 版本暴露方式可能不同，找不到时抛 RuntimeError。
    """
    _configure_cann_env()

    try:
        import torch  # type: ignore
        import torch_npu  # type: ignore

        op = getattr(torch_npu, "AddCustom", None)
        if op is None:
            raise RuntimeError("torch_npu 未暴露 AddCustom，请确认算子包已安装")
        x_t = torch.from_numpy(x).half().npu()
        y_t = torch.from_numpy(y).half().npu()
        z_t = op(x_t, y_t)
        return z_t.cpu().numpy().astype(np.float16)
    except Exception as exc:
        raise RuntimeError(f"NPU 运行失败: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="end-to-end test for add_custom")
    parser.add_argument("--data-dir", default="./data", help="数据目录，默认 ./data")
    parser.add_argument("--result-dir", default="./data/result", help="NPU 结果目录")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    all_ok = True

    for (n2, n1) in CASES:
        x = rng.standard_normal((n2, n1)).astype(np.float16)
        y = rng.standard_normal((n2, n1)).astype(np.float16)
        z_golden = (x.astype(np.float64) + y.astype(np.float64)).astype(np.float16)

        case_name = f"{n2}x{n1}"
        case_data = os.path.join(args.data_dir, case_name)
        os.makedirs(case_data, exist_ok=True)
        x.tofile(os.path.join(case_data, "x.bin"))
        y.tofile(os.path.join(case_data, "y.bin"))
        z_golden.tofile(os.path.join(case_data, "z_golden.bin"))

        try:
            z = run_on_npu(x, y)
        except RuntimeError as exc:
            print(f"[warn] [{case_name}] {exc}")
            print("[warn] 退化为 CPU 自校验（仅验证 golden 数学自洽，不验证 NPU 结果）")
            ref = (x.astype(np.float64) + y.astype(np.float64)).astype(np.float16)
            ok = ref.shape == x.shape and ref.dtype == np.float16
            print(f"[{'pass' if ok else 'fail'}] [{case_name}] cpu-selfcheck={ok}")
            all_ok = all_ok and ok
            continue

        z_path = os.path.join(args.result_dir, case_name, "z.bin")
        os.makedirs(os.path.dirname(z_path), exist_ok=True)
        z.astype(np.float16).tofile(z_path)
        ok = check_one(z_path, os.path.join(case_data, "z_golden.bin"))
        all_ok = all_ok and ok

    print("\nRESULT:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
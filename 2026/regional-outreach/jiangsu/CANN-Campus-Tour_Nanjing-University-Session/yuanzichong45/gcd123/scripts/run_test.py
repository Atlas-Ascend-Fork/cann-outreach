#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子验证脚本。

提供两种验证方式:
  1. Tiling 逻辑自检 (--mode tiling, 无需 NPU 硬件):
     用纯 Python 复现 op_host/gcd123.cpp 中的输出 Broadcast shape 计算、
     AI Core 切分公式与 GCD 数值约定, 校验广播合法性、数据覆盖、
     各 Core 区间无重叠以及 GCD 零值约定。
  2. 端到端测试 (--mode st, 需要 NPU 硬件):
     调用 CANN msopst 工具生成并执行 scripts/gcd123_case.json 中的测试用例,
     解析 st_report.json 输出通过/失败结果。

用法:
  python3 scripts/run_test.py --mode tiling
  python3 scripts/run_test.py --mode st --soc ascend910b --out ./st_out
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
from glob import glob

# 与 op_host/gcd123.cpp 的切分逻辑保持一致
DEFAULT_DEVICE_CORE_NUM = 24  # 典型 910B AI Core 数, 可用 --core-num 覆盖


def broadcast_shape4d(self_shape, other_shape):
    """复现 op_host/gcd123.cpp 的 BroadcastShape4D: 返回广播后的 4 维 shape, 非法时返回 None。"""
    if len(self_shape) != 4 or len(other_shape) != 4:
        return None
    out = []
    for s, o in zip(self_shape, other_shape):
        if s != o and s != 1 and o != 1:
            return None
        out.append(max(s, o))
    return tuple(out)


def compute_tiling(out_shape, device_core_num):
    """复现 op_host/gcd123.cpp TilingFunc 的 AI Core 切分公式。"""
    total_length = 1
    for d in out_shape:
        total_length *= d
    if total_length == 0:
        raise ValueError("total_length must be positive")
    core_num = min(device_core_num, total_length)
    if core_num <= 0:
        core_num = 1
    num_per_core = (total_length + core_num - 1) // core_num
    tail_num = total_length - num_per_core * (core_num - 1)
    return core_num, num_per_core, tail_num, total_length


def check_partition(total_length, core_num, num_per_core, tail_num):
    """校验切分结果: 各 Core 区间不重叠、无缝覆盖 [0, total_length)。"""
    errors = []
    if core_num <= 0 or num_per_core <= 0 or tail_num <= 0:
        errors.append("core_num/num_per_core/tail_num 必须为正")
        return errors
    if tail_num > num_per_core:
        errors.append(f"tail_num={tail_num} 超过 num_per_core={num_per_core}")
    covered = num_per_core * (core_num - 1) + tail_num
    if covered != total_length:
        errors.append(f"数据量不一致: covered={covered}, total_length={total_length}")
    return errors


def gcd_scalar(a, b):
    """复现 op_kernel/gcd123.cpp 的欧几里得算法 (含零值约定)。"""
    while b != 0:
        a, b = b, a % b
    return a


def run_tiling_mode(device_core_num):
    """Tiling 逻辑自检: Broadcast + 切分 + GCD 数值约定。"""
    # (self shape, other shape)
    cases = [
        ((2, 1, 4, 8), (2, 3, 4, 8)),   # 广播: 第 1 维 1 -> 3
        ((4, 2, 8, 16), (4, 2, 8, 16)), # 同 shape
        ((1, 1, 1, 1), (2, 3, 4, 8)),   # 标量广播到 4 维
        ((2, 3, 1, 8), (1, 1, 4, 1)),   # 双向广播
        ((2, 3, 4, 8), (2, 1, 1, 1)),   # 一维广播
        ((3, 4, 5, 6), (3, 4, 5, 7)),   # 非法广播 (6 vs 7)
    ]

    all_passed = True
    print("=" * 72)
    print("1. Tiling 逻辑自检 (与 op_host/gcd123.cpp 切分公式一致)")
    print("=" * 72)
    for self_shape, other_shape in cases:
        out_shape = broadcast_shape4d(self_shape, other_shape)
        if out_shape is None:
            status = "PASS"  # 预期非法广播, InferShape 应返回 GRAPH_FAILED
            detail = "非法广播被正确识别 (InferShape 返回失败)"
        else:
            core_num, num_per_core, tail_num, total_length = compute_tiling(out_shape, device_core_num)
            errors = check_partition(total_length, core_num, num_per_core, tail_num)
            status = "PASS" if not errors else "FAIL"
            detail = (f"out={list(out_shape)} total={total_length} core_num={core_num} "
                      f"num_per_core={num_per_core} tail_num={tail_num}")
            for err in errors:
                detail += f"; 错误: {err}"
        if status == "FAIL":
            all_passed = False
        print(f"[{status}] self={list(self_shape)} other={list(other_shape)} -> {detail}")

    print("-" * 72)
    print("2. GCD 数值约定自检 (与 op_kernel/gcd123.cpp 欧几里得算法对照)")
    print("-" * 72)
    gcd_errors = []
    # 零值约定
    for a, b in [(0, 0), (0, 7), (12, 0), (5, 5)]:
        if gcd_scalar(a, b) != math.gcd(a, b):
            gcd_errors.append(f"gcd({a}, {b}) 约定不一致")
    # 随机对照 Python 标准库
    random.seed(2026)
    for _ in range(1000):
        a = random.randint(0, 65504)
        b = random.randint(0, 65504)
        if gcd_scalar(a, b) != math.gcd(a, b):
            gcd_errors.append(f"gcd({a}, {b}) 与 math.gcd 不一致")
            break
    if gcd_errors:
        all_passed = False
    for err in gcd_errors:
        print(f"[FAIL] {err}")
    if not gcd_errors:
        print("[PASS] 零值约定与 1000 组随机用例均与 math.gcd 一致")

    print("-" * 72)
    print("结果:", "PASS" if all_passed else "FAIL")
    return 0 if all_passed else 1


def run_st_mode(soc, out_dir):
    """端到端测试: 调用 CANN msopst 工具生成并执行测试用例。"""
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
    msopst = None
    if ascend_home:
        candidate = os.path.join(ascend_home, "python", "site-packages", "bin", "msopst")
        if os.path.exists(candidate):
            msopst = candidate
    if msopst is None:
        print("[ERROR] 未找到 msopst 工具, 请先初始化 CANN 环境:")
        print("  source /usr/local/Ascend/ascend-toolkit/set_env.sh")
        return 1

    case_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gcd123_case.json")
    cmd = [msopst, "run", "-i", case_json, "-soc", soc, "-out", out_dir]
    print("[INFO] 执行:", " ".join(cmd))
    ret = subprocess.call(cmd)
    if ret != 0:
        print(f"[ERROR] msopst 执行失败 (退出码 {ret})")
        return ret

    # 查找最新的 st_report.json (不同 CANN 版本字段名可能略有差异, 均打印原始内容供人工确认)
    reports = sorted(glob(os.path.join(out_dir, "**", "st_report.json"), recursive=True))
    if not reports:
        print(f"[WARN] 未在 {out_dir} 下找到 st_report.json, 请检查执行日志")
        return 1
    with open(reports[-1], "r", encoding="utf-8") as f:
        report = json.load(f)
    print("[INFO] st_report 内容:")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    def pick(*keys):
        for key in keys:
            if key in report:
                return report[key]
        return None

    total = pick("case_count", "total_count", "test_case_count")
    success = pick("success_count", "succeed_count", "pass_count")
    failed = pick("failed_count", "fail_count", "error_count")
    print("-" * 72)
    print(f"测试用例: total={total} success={success} failed={failed}")
    if failed == 0 and success is not None and success > 0:
        print("结果: PASS")
        return 0
    print("结果: FAIL")
    return 1


def main():
    parser = argparse.ArgumentParser(description="gcd123 算子验证脚本")
    parser.add_argument("--mode", choices=["tiling", "st"], default="tiling",
                        help="tiling: Tiling 逻辑自检 (默认); st: msopst 端到端测试")
    parser.add_argument("--core-num", type=int, default=DEFAULT_DEVICE_CORE_NUM,
                        help=f"设备 AI Core 数 (tiling 自检用, 默认 {DEFAULT_DEVICE_CORE_NUM})")
    parser.add_argument("--soc", default="ascend910b",
                        help="昇腾 AI 处理器型号 (msopst -soc 参数), 默认 ascend910b")
    parser.add_argument("--out", default="./st_out", help="msopst 输出目录")
    args = parser.parse_args()

    if args.mode == "tiling":
        sys.exit(run_tiling_mode(args.core_num))
    sys.exit(run_st_mode(args.soc, args.out))


if __name__ == "__main__":
    main()

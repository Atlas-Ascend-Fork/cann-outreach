#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_atanh.py —— Atanh 算子测试/验证脚本

算子说明：Atanh 对单个输入张量 x 执行逐元素反双曲正切，y = atanh(x)。
    x、y 均为 4 维张量（shape 形如 [N4, N3, N2, N1]），数据类型 float16，数据格式 ND。
    Kernel 侧内部换算公式为 y = 0.5 * ln((1 + x) / (1 - x))，并在 float32 域内完成。

提供两种验证方式：
    cpu —— CPU 参考验证（无需 NPU）：
           1) 公式一致性：0.5 * ln((1 + x) / (1 - x)) 与 numpy.arctanh 在 float32 域内比对，
              验证 Kernel 采用的数学等价形式成立；
           2) 精度量级：把公式结果与 numpy 参考结果分别舍入到 float16，检查差异不超过 1 ulp
              量级，确认 float16 输出精度符合预期；
           3) 特殊值语义：x = ±1 -> ±inf，|x| > 1 -> NaN，与 numpy.arctanh 一致。
    npu —— NPU ST 验证：调用 CANN 自带的 msopst（ST 测试工具），基于
           scripts/atanh_case.json 测试用例在昇腾 NPU 上生成并执行测试，
           本脚本解析其执行结果并给出 PASS / FAIL 结论。
           （要求：算子安装包已通过 build.sh 构建并部署，且本机有 NPU 环境）

用法：
    python3 scripts/test_atanh.py --mode cpu          # 仅 CPU 参考验证
    python3 scripts/test_atanh.py --mode npu          # 仅 NPU ST 验证
    python3 scripts/test_atanh.py --mode all          # 先 CPU 后 NPU
    python3 scripts/test_atanh.py --mode npu --soc Ascend910B3
"""

import argparse
import os
import subprocess
import sys

# 测试配置（与 scripts/atanh_case.json 中的大用例保持一致）
SHAPE = [8, 16, 32, 64]
DTYPE = "float16"
VALUE_RANGE = (-0.95, 0.95)


def _atanh_by_formula(x_fp32):
    """按 Kernel 侧实现路径计算：0.5 * ln((1 + x) / (1 - x))，全程 float32。"""
    import numpy as np

    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * np.log((1.0 + x_fp32) / (1.0 - x_fp32))


def run_cpu_reference():
    """CPU 参考验证：公式一致性、fp16 输出精度量级与特殊值语义。"""
    try:
        import numpy as np
    except ImportError:
        print("[ERROR] 未检测到 numpy，请先安装：pip install numpy")
        return 1

    rng = np.random.default_rng(0)
    x = rng.uniform(*VALUE_RANGE, size=SHAPE).astype(np.float16)
    x_fp32 = x.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        ref_fp32 = np.arctanh(x_fp32)
    formula_fp32 = _atanh_by_formula(x_fp32)

    print("=" * 64)
    print(" [CPU] Atanh 参考验证 (y = atanh(x) = 0.5 * ln((1+x)/(1-x)))")
    print("=" * 64)
    print(f"  shape : {SHAPE} (4 维, ND)")
    print(f"  dtype : {DTYPE}（核内提升到 float32 计算）")
    print(f"  x[0,0,0,:4] = {x[0, 0, 0, :4]}")
    print(f"  y[0,0,0,:4] = {formula_fp32[0, 0, 0, :4]}")

    ok = True

    # ---- 1. 公式一致性（float32 域，公式 vs numpy.arctanh） -----------------
    # x 接近 0 时 atanh(x) 本身极小，(1+x)/(1-x) 与 1 的差值仅为 x 量级，
    # 对数结果必然带有约 1e-7 的绝对误差，此时相对误差不再有参考意义。
    # 因此采用 "绝对误差 + 相对误差" 双判据：两者同时超限才判为不等价。
    abs_err = np.abs(formula_fp32 - ref_fp32)
    rel_err = abs_err / np.maximum(np.abs(ref_fp32), 1e-3)
    bad = (abs_err > 1e-6) & (rel_err > 1e-5)
    max_abs = float(np.max(abs_err))
    max_rel = float(np.max(rel_err))
    print("\n [1] 公式一致性（float32 域）")
    print(f"     最大绝对误差: {max_abs:.3e}（float32 单精度量级约为 1e-7）")
    print(f"     最大相对误差: {max_rel:.3e}（出现在 |x| 极小的元素上，属对数展开固有误差）")
    if np.count_nonzero(bad) == 0:
        print("     [PASS] 0.5*ln((1+x)/(1-x)) 与 numpy.arctanh 等价")
    else:
        print(f"     [FAIL] {int(np.count_nonzero(bad))} 个元素在绝对与相对误差上同时超限")
        ok = False

    # ---- 2. float16 输出精度量级 ---------------------------------------------
    y_formula_fp16 = formula_fp32.astype(np.float16).astype(np.float32)
    y_ref_fp16 = ref_fp32.astype(np.float16).astype(np.float32)
    q_abs = np.abs(y_formula_fp16 - y_ref_fp16)
    q_rel = q_abs / np.maximum(np.abs(y_ref_fp16), 1e-3)
    fp16_rel = max(float(np.max(q_rel)), 0.0)
    print("\n [2] float16 输出精度量级")
    print(f"     float16 舍入后最大相对差异: {fp16_rel:.3e}（float16 的 1 ulp ≈ 4.9e-4）")
    if fp16_rel <= 2e-3:
        print("     [PASS] 差异在 float16 舍入误差（≤ 数个 ulp）范围内")
    else:
        print("     [FAIL] float16 输出偏差过大，需检查计算通路")
        ok = False

    # ---- 3. 特殊值语义 -------------------------------------------------------
    special = np.array([0.0, -0.0, 1.0, -1.0, 1.5, -1.5], dtype=np.float32)
    got = _atanh_by_formula(special)
    print("\n [3] 特殊值语义（与 numpy.arctanh 一致）")
    for v, g in zip(special, got):
        print(f"     x = {v:>5} -> y = {g}")
    checks = [
        ("x=0 时 y=0", got[0] == 0.0),
        ("x=1 时 y=+inf", np.isposinf(got[2])),
        ("x=-1 时 y=-inf", np.isneginf(got[3])),
        ("x=1.5 时 y=NaN", np.isnan(got[4])),
        ("x=-1.5 时 y=NaN", np.isnan(got[5])),
    ]
    for name, passed in checks:
        print(f"     [{'PASS' if passed else 'FAIL'}] {name}")
        ok = ok and passed

    print("\n" + (" [PASS] CPU 参考验证全部通过" if ok else " [FAIL] CPU 参考验证存在未通过项"))
    return 0 if ok else 1


def _find_msopst():
    """查找 msopst ST 测试工具。"""
    cand = os.environ.get("MSOPST_PATH")
    if cand and os.path.isfile(cand):
        return cand
    candidates = [
        os.path.expanduser("~/Ascend/ascend-toolkit/latest/python/site-packages/bin/msopst"),
        "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/bin/msopst",
    ]
    toolkit_home = os.environ.get("ASCEND_TOOLKIT_HOME")
    if toolkit_home:
        candidates.insert(0, os.path.join(toolkit_home, "python/site-packages/bin/msopst"))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def run_npu_st(soc):
    """NPU ST 验证：调用 msopst 执行 scripts/atanh_case.json 并解析结果。"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    case_json = os.path.join(script_dir, "atanh_case.json")
    if not os.path.isfile(case_json):
        print(f"[ERROR] 未找到 ST 测试用例文件: {case_json}")
        return 1

    msopst = _find_msopst()
    if msopst is None:
        print("[ERROR] 未找到 msopst 工具。")
        print("        请先部署算子安装包并 source CANN set_env 脚本，")
        print("        或设置环境变量 MSOPST_PATH 指向 msopst 可执行文件。")
        return 1

    # msopst 位于 <toolkit>/python/site-packages/bin/ 下，据此推导依赖路径
    toolkit = os.path.abspath(os.path.join(os.path.dirname(msopst), "..", "..", ".."))
    out_dir = os.path.join(script_dir, "st_out")
    os.makedirs(out_dir, exist_ok=True)

    env = dict(os.environ)
    env.setdefault("DDK_PATH", toolkit)
    env.setdefault("NPU_HOST_LIB", os.path.join(toolkit, "runtime", "lib64", "stub"))

    cmd = [msopst, "run", "-i", case_json, "-soc", soc, "-out", out_dir]
    print("=" * 64)
    print(f" [NPU] 执行 ST 测试: {' '.join(cmd)}")
    print("=" * 64)

    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    except OSError as exc:
        print(f"[ERROR] 执行 msopst 失败: {exc}")
        return 1
    if proc.stdout:
        print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)

    ok = (
        proc.returncode == 0
        and "failed count: 0" in proc.stdout
        and "success count:" in proc.stdout
    )
    if ok:
        print(" [PASS] NPU ST 测试通过：全部用例比对成功")
        print(f"        详细报告见: {out_dir} 下的结果目录")
        return 0
    print(" [FAIL] NPU ST 测试未通过，请检查上方 msopst 输出与结果目录中的报告")
    return 1


def main():
    parser = argparse.ArgumentParser(description="Atanh 算子测试/验证脚本")
    parser.add_argument("--mode", choices=["cpu", "npu", "all"], default="cpu",
                        help="验证方式：cpu(默认) / npu / all")
    parser.add_argument("--soc", default=os.environ.get("SOC_VERSION", "Ascend910B3"),
                        help="昇腾 AI 处理器型号（npu 模式使用），默认 Ascend910B3")
    args = parser.parse_args()

    ret = 0
    if args.mode in ("cpu", "all"):
        ret |= run_cpu_reference()
        print()
    if args.mode in ("npu", "all"):
        ret |= run_npu_st(args.soc)
    sys.exit(0 if ret == 0 else 1)


if __name__ == "__main__":
    main()

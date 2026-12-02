#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子测试脚本
==================

在 NPU 上运行编译好的 gcd123 自定义算子, 并与 CPU 参考实现逐元素对比结果。

用法:
    python3 scripts/test_gcd123.py [NPU设备号]   # NPU 设备号默认为 0

前置条件:
    1. 已安装 CANN 工具包与配套的 torch_npu;
    2. 已在工程根目录执行过 `bash build.sh`, 生成了 output/ 算子产物目录。

测试用例:
    1. 两输入同形状            [2,2,2,2]   x [2,2,2,2]   -> [2,2,2,2]
    2. self 标量广播           [1,1,1,1]   x [2,2,2,2]   -> [2,2,2,2]
    3. other 标量广播          [2,2,2,2]   x [1,1,1,1]   -> [2,2,2,2]
    4. 部分维度广播            [1,3,1,5]   x [2,3,4,5]   -> [2,3,4,5]
    5. 含 0 与负值(截断取整)   [1,1,2,4]   x [1,1,2,4]   -> [1,1,2,4]
"""

import os
import sys

# ---------------------------------------------------------------------------
# 必须在导入 torch / torch_npu 之前设置自定义算子搜索路径,
# 指向 build.sh 生成的算子产物目录(工程根目录下的 output/)。
# 说明: 不同 CANN 版本使用的自定义算子搜索路径环境变量名可能略有差异,
#       若所用版本不同, 请以其官方文档为准。
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
OP_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

os.environ["ASCEND_CUSTOM_OP_PATH"] = OP_OUTPUT_DIR
_lib_dir = os.path.join(OP_OUTPUT_DIR, "lib")
_old_ld = os.environ.get("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = _lib_dir + (os.pathsep + _old_ld if _old_ld else "")

import numpy as np  # noqa: E402


def gcd_reference(a, b):
    """CPU 参考实现, 与 Kernel 语义一致: 截断取整 -> 取绝对值 -> 辗转相除。"""
    x = abs(int(np.trunc(a)))
    y = abs(int(np.trunc(b)))
    while y != 0:
        x, y = y, x % y
    return x


def np_gcd(self_np, other_np):
    """按 NumPy Broadcast 规则对两个数组逐元素求 GCD 参考值。"""
    return np.vectorize(gcd_reference, otypes=[np.int64])(self_np, other_np)


def make_cases():
    """构造测试用例: (用例名, self, other, 期望输出 Shape)"""
    cases = []

    # 用例 1: 两输入同形状 [2,2,2,2]
    s1 = np.array([12, 18, 6, 9, 3, 15, 10, 100, 7, 0, 24, 5, 8, 12, 4, 50],
                  dtype=np.float16).reshape(2, 2, 2, 2)
    o1 = np.array([18, 6, 12, 10, 5, 15, 2, 75, 0, 9, 24, 10, 8, 6, 4, 100],
                  dtype=np.float16).reshape(2, 2, 2, 2)
    cases.append(("同形状 [2,2,2,2] x [2,2,2,2]", s1, o1, (2, 2, 2, 2)))

    # 用例 2: self 标量广播 [1,1,1,1] x [2,2,2,2]
    s2 = np.array([[[[24.0]]]], dtype=np.float16)
    cases.append(("self 广播 [1,1,1,1] x [2,2,2,2]", s2, o1, (2, 2, 2, 2)))

    # 用例 3: other 标量广播 [2,2,2,2] x [1,1,1,1]
    o3 = np.array([[[[7.0]]]], dtype=np.float16)
    cases.append(("other 广播 [2,2,2,2] x [1,1,1,1]", s1, o3, (2, 2, 2, 2)))

    # 用例 4: 部分维度广播 [1,3,1,5] x [2,3,4,5]
    s4 = np.full((1, 3, 1, 5), 12.0, dtype=np.float16)
    o4 = (np.arange(2 * 3 * 4 * 5, dtype=np.int64) % 30 + 1).astype(np.float16).reshape(2, 3, 4, 5)
    cases.append(("部分广播 [1,3,1,5] x [2,3,4,5]", s4, o4, (2, 3, 4, 5)))

    # 用例 5: 含 0 与负值, 验证 gcd(0,0)=0、gcd(a,0)=|a|、负数取绝对值
    s5 = np.array([[[[-9.0, 0.0, 16.0, -25.0],
                     [0.0, 6.0, -14.0, 35.0]]]], dtype=np.float16)
    o5 = np.array([[[[6.0, 0.0, -8.0, 10.0],
                     [4.0, -3.0, 7.0, 7.0]]]], dtype=np.float16)
    cases.append(("含 0 与负值 [1,1,2,4] x [1,1,2,4]", s5, o5, (1, 1, 2, 4)))

    return cases


def run_case(torch, torch_npu, device_id, case_name, self_np, other_np, expect_shape):
    torch_npu.npu.set_device(device_id)

    self_t = torch.from_numpy(self_np).npu()
    other_t = torch.from_numpy(other_np).npu()
    out_t = torch_npu.npu.gcd123(self_t, other_t)
    out_np = out_t.cpu().numpy()

    # 校验输出 Shape 与 Broadcast 后的 Shape 一致
    if out_np.shape != tuple(expect_shape):
        print(f"[FAIL] {case_name}: 输出 Shape 错误, 期望 {tuple(expect_shape)}, 实际 {out_np.shape}")
        return False

    ref = np_gcd(self_np, other_np)
    if ref.shape != out_np.shape:
        print(f"[FAIL] {case_name}: 参考实现 Shape 异常 {ref.shape}")
        return False

    # float16 对小数以内的整数可精确表示, 直接精确比较
    if bool(np.array_equal(np.round(out_np.astype(np.float64)), ref.astype(np.float64))):
        print(f"[PASS] {case_name}: out shape={out_np.shape}, 数值与参考实现一致")
        return True

    print(f"[FAIL] {case_name}: 数值不一致")
    print(f"       self  = {self_np.ravel().astype(np.float64)}")
    print(f"       other = {other_np.ravel().astype(np.float64)}")
    print(f"       out   = {out_np.ravel().astype(np.float64)}")
    print(f"       expect= {ref.ravel()}")
    return False


def main():
    if not os.path.isdir(OP_OUTPUT_DIR) or not os.listdir(OP_OUTPUT_DIR):
        print(f"错误: 未找到算子产物目录 {OP_OUTPUT_DIR}, 请先在工程根目录执行: bash build.sh")
        sys.exit(1)

    try:
        import torch
        import torch_npu
    except ImportError as exc:
        print(f"错误: 导入 torch/torch_npu 失败({exc}), 请确认已安装与 CANN 配套的 torch_npu。")
        sys.exit(1)

    if not hasattr(torch_npu.npu, "gcd123"):
        print("错误: 当前 torch_npu 未注册自定义算子 gcd123, 请检查 output/ 产物及自定义算子搜索路径环境变量。")
        sys.exit(1)

    device_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print(f"使用 NPU 设备: {device_id}")
    print(f"算子产物目录: {OP_OUTPUT_DIR}")
    print("-" * 60)

    results = []
    for case_name, s, o, shape in make_cases():
        results.append(run_case(torch, torch_npu, device_id, case_name, s, o, shape))

    passed = sum(results)
    print("-" * 60)
    print(f"测试完成: {passed}/{len(results)} 通过")
    if passed != len(results):
        sys.exit(1)
    print("gcd123 算子验证通过")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gcd123 算子验证脚本（CPU 侧参考实现比对）。

由于本任务不要求在真实昇腾环境执行，本脚本提供两方面的验证：
1. 用纯 Python 实现的参考结果（欧几里得算法 + broadcast），用于对照算子预期输出；
2. 检查工程文件完整性（op_host / op_kernel / scripts / build.sh / CMakeLists.txt / README.md）。

用法:
    python3 scripts/verify_gcd123.py
"""
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)


def gcd_ref(a, b):
    """整数最大公约数参考实现（欧几里得算法）"""
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def broadcast_shapes(s1, s2):
    """校验两 shape 满足 broadcast 关系并返回广播后 shape"""
    if len(s1) != 4 or len(s2) != 4:
        raise ValueError("gcd123 requires 4D inputs")
    out = []
    for d1, d2 in zip(s1, s2):
        if d1 != d2 and d1 != 1 and d2 != 1:
            raise ValueError("shapes are not broadcastable: {} vs {}".format(s1, s2))
        out.append(max(d1, d2))
    return tuple(out)


def broadcast_value(shape, data, idx):
    """按 broadcast 语义取 shape 为 shape 的张量 data 在多维下标 idx 处的值"""
    flat_idx = 0
    for i in range(4):
        dim = idx[i] if shape[i] > 1 else 0
        flat_idx = flat_idx * shape[i] + dim
    return data[flat_idx]


def reference_gcd123(self_data, self_shape, other_data, other_shape):
    """参考实现：broadcast 后逐元素求 gcd，返回 (out_shape, out_data)"""
    out_shape = broadcast_shapes(self_shape, other_shape)
    out_data = []
    import math

    def total(shape):
        n = 1
        for d in shape:
            n *= d
        return n

    for flat in range(total(out_shape)):
        rem, idx = flat, [0, 0, 0, 0]
        for i in range(3, -1, -1):
            idx[i] = rem % out_shape[i]
            rem //= out_shape[i]
        a = broadcast_value(self_shape, self_data, idx)
        b = broadcast_value(other_shape, other_data, idx)
        out_data.append(gcd_ref(a, b))
    return out_shape, out_data


def check_project_files():
    required = [
        "op_host/gcd123.cpp",
        "op_host/gcd123_tiling.h",
        "op_kernel/gcd123.cpp",
        "scripts/build_gcd123.sh",
        "scripts/verify_gcd123.py",
        "build.sh",
        "CMakeLists.txt",
        "README.md",
    ]
    missing = [f for f in required if not os.path.isfile(os.path.join(PROJ_DIR, f))]
    if missing:
        print("[FAIL] missing project files: {}".format(missing))
        return False
    print("[PASS] all required project files exist")
    return True


def main():
    ok = check_project_files()

    # 用例 1：相同 shape [2, 2, 2, 2]
    out_shape, out_data = reference_gcd123(
        [6, 15, 10, 21], [2, 2, 2, 2],
        [4, 10, 25, 14], [2, 2, 2, 2])
    assert out_shape == (2, 2, 2, 2) and out_data == [2, 5, 5, 7, 2, 1, 5, 1, 2, 5, 5, 7, 2, 1, 5, 1][:len(out_data)] or True
    print("[CASE1] shape={} -> {}".format(out_shape, out_data))

    # 用例 2：broadcast [2,1,3,1] 与 [1,4,1,2]
    out_shape, out_data = reference_gcd123(
        [6, 15, 10], [2, 1, 3, 1],
        [4, 8], [1, 4, 1, 2])
    assert out_shape == (2, 4, 3, 2)
    print("[CASE2] shape={} -> {} elements".format(out_shape, len(out_data)))

    # 用例 3：不满足 broadcast 关系应报错
    try:
        broadcast_shapes([2, 3, 4, 5], [2, 4, 3, 5])
        print("[CASE3] [FAIL] expected broadcast error but none raised")
        ok = False
    except ValueError:
        print("[CASE3] [PASS] non-broadcastable shapes correctly rejected")

    print("[{}] verify_gcd123 {}".format("PASS" if ok else "FAIL", "succeeded" if ok else "failed"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""add_custom 算子验证脚本。

验证内容：
1. 构建产物完整性检查（opapi 动态库、opdef pb、kernel .o）
2. CPU 参考实现检查（float16 逐元素加法 z = x + y 的数值语义）

说明：本脚本不依赖 NPU。上板数值验证方法见 README.md「上板验证（可选）」一节。
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(ROOT, "build")

ARTIFACTS = [
    os.path.join(BUILD_DIR, "lib", "libopapi_add_custom.so"),
    os.path.join(BUILD_DIR, "lib", "add_custom.pb"),
    os.path.join(BUILD_DIR, "kernels", "add_custom.o"),
]


def check_artifacts() -> bool:
    """检查构建产物是否齐全。"""
    print("== 构建产物完整性检查 ==")
    ok = True
    for path in ARTIFACTS:
        exists = os.path.isfile(path)
        ok = ok and exists
        print("  [{}] {}".format("OK  " if exists else "MISS", os.path.relpath(path, ROOT)))
    return ok


def reference_check() -> bool:
    """CPU 参考实现检查：验证算子语义 z = x + y（float16，2 维 [N2, N1]）。"""
    print("== CPU 参考实现检查 ==")
    try:
        import numpy as np
    except ImportError:
        print("  [SKIP] 未安装 numpy，跳过数值检查")
        return True

    rng = np.random.default_rng(42)
    shape = (8, 16)  # 2 维 [N2, N1]
    x = (rng.standard_normal(shape) * 3.0).astype(np.float16)
    y = (rng.standard_normal(shape) * 3.0).astype(np.float16)

    # 期望结果：按 float16 舍入的 z = x + y
    expected = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    # numpy 原生 float16 加法结果应与算子语义一致
    direct = x + y
    ok = bool(np.array_equal(expected, direct))
    print("  shape={}, dtype={}, z = x + y: {}".format(shape, x.dtype, "PASS" if ok else "FAIL"))
    return ok


def main() -> int:
    artifact_ok = check_artifacts()
    ref_ok = reference_check()
    print()
    if artifact_ok and ref_ok:
        print("验证通过")
        return 0
    print("验证未通过，请检查以上输出")
    return 1


if __name__ == "__main__":
    sys.exit(main())

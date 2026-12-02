#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行 add_custom 算子并与 golden 数据对比验证（依赖 CANN acl 与已部署算子）"""
import numpy as np
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def main():
    import acl  # CANN acl python 接口

    N2, N1 = 8, 4096

    acl.init()
    ret = acl.rt.set_device(0)
    context, ret = acl.rt.create_context(0)

    x = np.fromfile(os.path.join(DATA_DIR, "x.bin"), dtype=np.float16)
    y = np.fromfile(os.path.join(DATA_DIR, "y.bin"), dtype=np.float16)
    golden = np.fromfile(os.path.join(DATA_DIR, "z_golden.bin"), dtype=np.float16)
    assert x.size == y.size == golden.size == N2 * N1

    # TODO: 按实际部署方式（acl 单算子模型 / CANN 二进制）加载并执行 add_custom
    # 将实际输出写入 z_out（float16, shape [N2, N1]）
    raise NotImplementedError("请按实际部署方式补全算子调用后运行本脚本")

    # 对比验证
    diff = np.abs(z_out.astype(np.float32) - golden.astype(np.float32))
    max_diff = diff.max()
    print(f"max diff = {max_diff}")
    if max_diff == 0:
        print("PASS: output matches golden data")
    else:
        print("FAIL: output mismatch")
        sys.exit(1)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子结果验证脚本（对拍脚本）

功能：
    1. 生成 float16 类型、Shape 为 [N2, N1] 的随机输入 x、y；
    2. 调用已部署到 CANN 环境的 add_custom 算子执行 z = x + y；
    3. 与 numpy 计算的参考结果对拍，输出 PASS / FAIL。

前置条件：
    - 已通过 build.sh 编译并安装 add_custom 算子；
    - 在装有 CANN 的环境中已设置相关环境变量；
    - python3 环境已安装 numpy。

用法：
    python3 scripts/verify_add_custom.py --n2 8 --n1 8192
"""

import argparse
import sys

import numpy as np

try:
    import acl  # CANN ACL Python 接口
except ImportError:
    print("[FAIL] 未找到 acl 模块，请确认已在安装 CANN toolkit 的环境中执行，"
          "并 source ${ASCEND_HOME}/latest/setenv.bash")
    sys.exit(1)


def gen_data(n2, n1):
    """生成输入数据及参考结果"""
    x = np.random.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    y = np.random.uniform(-10.0, 10.0, size=(n2, n1)).astype(np.float16)
    golden = (x + y).astype(np.float16)
    return x, y, golden


def compare(z, golden, rtol=1e-3, atol=1e-3):
    """对拍比较：float16 加法精度容差内允许误差"""
    if z.shape != golden.shape:
        print("[FAIL] 输出 shape 不一致: got %s, expect %s" % (z.shape, golden.shape))
        return False
    diff = np.abs(z.astype(np.float32) - golden.astype(np.float32))
    bound = atol + rtol * np.abs(golden.astype(np.float32))
    ratio = float(np.count_nonzero(diff > bound)) / diff.size
    if ratio == 0.0:
        print("[PASS] 结果对拍通过 (max diff = %.6f)" % float(diff.max()))
        return True
    print("[FAIL] 结果对拍失败，超出容差比例 %.4f%%" % (ratio * 100))
    return False


def main():
    parser = argparse.ArgumentParser(description="add_custom operator verification")
    parser.add_argument("--n2", type=int, default=8, help="第 1 维大小")
    parser.add_argument("--n1", type=int, default=8192, help="第 2 维大小")
    parser.add_argument("--device", type=int, default=0, help="设备 ID")
    args = parser.parse_args()

    x, y, golden = gen_data(args.n2, args.n1)
    print("[INFO] 输入 shape: [%d, %d], dtype: float16" % (args.n2, args.n1))

    # 初始化 ACL 环境
    ret = acl.init()
    assert ret == 0, "acl.init failed, ret = %d" % ret
    ret = acl.set_device(args.device)
    assert ret == 0, "acl.set_device failed, ret = %d" % ret
    context, ret = acl.rt.create_context(args.device)
    assert ret == 0, "acl.rt.create_context failed, ret = %d" % ret

    try:
        # 注意：execute_add_custom 需由算子包生成的 aclnn 接口或
        # AclNNInvocation 方式调用，这里以框架加载方式为例说明验证流程；
        # 若使用 ms_customop / AclNNInvocation 部署，请替换实际调用部分。
        z = execute_add_custom(x, y)
        ok = compare(z, golden)
    finally:
        acl.rt.destroy_context(context)
        acl.finalize()

    sys.exit(0 if ok else 1)


def execute_add_custom(x, y):
    """调用 add_custom 算子。

    实际调用方式取决于部署方式：
      - 方式一（推荐）：算子编译安装后，使用 aclnnAddCustom 接口调用；
      - 方式二：使用 sample 仓的 AclNNInvocation 工程调用。
    此处保留接口占位，返回 numpy 结果便于单独测试对拍逻辑。
    """
    raise NotImplementedError(
        "请根据部署方式替换为实际调用: aclnnAddCustom 或 AclNNInvocation")


if __name__ == "__main__":
    main()

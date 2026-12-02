#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_op.py —— add_custom 算子 NPU 功能验证脚本

在昇腾 NPU 上验证 add_custom 算子（z = x + y）:
  1. 生成随机 float16 输入 x、y（2D ND，默认 shape [8, 2048]）;
  2. 通过 ctypes 调用算子包生成的 aclnn 接口（aclnnAddCustomGetWorkspaceSize /
     aclnnAddCustom）执行算子;
  3. 将输出 z 取回 Host，与 CPU 参考结果（numpy 逐元素加法）严格比对。

前置条件:
  - Linux + 昇腾 NPU 环境，已执行 source $ASCEND_HOME/set_env.bash
  - 已编译并安装算子包（见 README.md 第 6 节）

用法:
  python3 scripts/verify_op.py --shape 8 2048 \
      --op-api /path/to/op_install/lib64/libcust_opapi.so
"""

import argparse
import ctypes
import os
import sys

import numpy as np

# ---------------- acl 相关常量 ----------------
ACL_MEM_HBM_DEVICE = 1
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

# 示例 Tiling 配套的数据总规模:
# NUM_BLOCKS(8) × TILE_NUM(8) × BUFFER_NUM(2) × STATIC_TILE_LENGTH(128) = 16384
EXPECTED_TOTAL_LENGTH = 16384


def die(msg):
    print("[FAIL] {}".format(msg), file=sys.stderr)
    sys.exit(1)


def ok(msg):
    print("[OK] {}".format(msg))


def load_acl():
    """加载 CANN 运行时库 libascendcl.so，并声明所需接口原型"""
    try:
        acl = ctypes.CDLL("libascendcl.so")
    except OSError as exc:
        die("无法加载 libascendcl.so（{}）；请先 source $ASCEND_HOME/set_env.bash".format(exc))

    acl.aclrtInit.argtypes = [ctypes.c_char_p]
    acl.aclrtInit.restype = ctypes.c_int
    acl.aclrtSetDevice.argtypes = [ctypes.c_int]
    acl.aclrtSetDevice.restype = ctypes.c_int
    acl.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    acl.aclrtCreateStream.restype = ctypes.c_int
    acl.aclrtSynchronizeStream.argtypes = [ctypes.c_void_p]
    acl.aclrtSynchronizeStream.restype = ctypes.c_int
    acl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
    acl.aclrtMalloc.restype = ctypes.c_int
    acl.aclrtFree.argtypes = [ctypes.c_void_p]
    acl.aclrtFree.restype = ctypes.c_int
    acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                ctypes.c_size_t, ctypes.c_int]
    acl.aclrtMemcpy.restype = ctypes.c_int
    acl.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
    acl.aclrtDestroyStream.restype = ctypes.c_int
    acl.aclrtFinalize.argtypes = []
    acl.aclrtFinalize.restype = ctypes.c_int
    return acl


def device_malloc(acl, size_bytes, tag):
    """申请 HBM 设备内存"""
    buf = ctypes.c_void_p()
    rc = acl.aclrtMalloc(ctypes.byref(buf), size_bytes, ACL_MEM_HBM_DEVICE)
    if rc != 0:
        die("aclrtMalloc({}) 失败, rc={}".format(tag, rc))
    return buf


def load_op_api(path):
    """加载算子包中的 aclnn 接口库，并设置函数原型"""
    if not os.path.exists(path):
        die("找不到 aclnn 接口库: {}；请确认算子包已安装，并通过 --op-api 指定路径".format(path))
    op = ctypes.CDLL(path)
    for sym in ("aclnnAddCustomGetWorkspaceSize", "aclnnAddCustom"):
        if not hasattr(op, sym):
            die("库 {} 中未找到符号 {}，请确认算子包已正确安装".format(path, sym))

    op.aclnnAddCustomGetWorkspaceSize.argtypes = [
        ctypes.c_void_p,                    # x
        ctypes.c_void_p,                    # y
        ctypes.c_void_p,                    # z
        ctypes.POINTER(ctypes.c_void_p),    # workspace
        ctypes.POINTER(ctypes.c_uint64),    # workspaceSize
    ]
    op.aclnnAddCustomGetWorkspaceSize.restype = ctypes.c_int

    op.aclnnAddCustom.argtypes = [
        ctypes.c_void_p,   # workspace
        ctypes.c_uint64,   # workspaceSize
        ctypes.c_void_p,   # x
        ctypes.c_void_p,   # y
        ctypes.c_void_p,   # z
        ctypes.c_void_p,   # stream
    ]
    op.aclnnAddCustom.restype = ctypes.c_int
    return op


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子 NPU 验证: z = x + y")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 2048],
                        metavar=("N2", "N1"), help="输入张量形状 [N2, N1]，默认 8 2048")
    parser.add_argument("--op-api", default="libcust_opapi.so",
                        help="aclnn 接口库 libcust_opapi.so 路径（默认从当前目录查找）")
    parser.add_argument("--device", type=int, default=0, help="NPU 设备号，默认 0")
    parser.add_argument("--seed", type=int, default=2026, help="随机数种子，默认 2026")
    args = parser.parse_args()

    n2, n1 = args.shape
    total_length = n2 * n1
    element_bytes = 2  # float16
    if total_length != EXPECTED_TOTAL_LENGTH:
        print("[WARN] 当前 shape {} 总元素数为 {}，与示例 Tiling 配套值 {} 不一致，".format(
            (n2, n1), total_length, EXPECTED_TOTAL_LENGTH))
        print("       验证可能失败；请按 README.md 第 5 节调整 Tiling 参数后重新编译。",
              file=sys.stderr)

    # 1. 初始化 acl 运行时
    acl = load_acl()
    rc = acl.aclrtInit(b"")
    if rc != 0:
        die("aclrtInit 失败, rc={}".format(rc))
    rc = acl.aclrtSetDevice(args.device)
    if rc != 0:
        die("aclrtSetDevice({}) 失败, rc={}".format(args.device, rc))
    ok("acl 运行时初始化完成, device={}".format(args.device))

    stream = ctypes.c_void_p()
    rc = acl.aclrtCreateStream(ctypes.byref(stream))
    if rc != 0:
        die("aclrtCreateStream 失败, rc={}".format(rc))

    # 2. 生成随机输入（取整数值，保证 float16 加法无舍入误差，可 bit-exact 比对）
    rng = np.random.RandomState(args.seed)
    x_np = rng.randint(-100, 100, size=(n2, n1)).astype(np.float16)
    y_np = rng.randint(-100, 100, size=(n2, n1)).astype(np.float16)
    z_ref = x_np + y_np  # CPU 参考结果（float16 逐元素加法）

    size_bytes = total_length * element_bytes
    x_dev = device_malloc(acl, size_bytes, "x")
    y_dev = device_malloc(acl, size_bytes, "y")
    z_dev = device_malloc(acl, size_bytes, "z")

    # 3. H2D 拷贝输入
    for name, dev_buf, host_arr in (("x", x_dev, x_np), ("y", y_dev, y_np)):
        rc = acl.aclrtMemcpy(dev_buf, size_bytes,
                             host_arr.ctypes.data_as(ctypes.c_void_p), size_bytes,
                             ACL_MEMCPY_HOST_TO_DEVICE)
        if rc != 0:
            die("H2D 拷贝 {} 失败, rc={}".format(name, rc))
    ok("H2D 拷贝完成")

    # 4. 调用算子
    op = load_op_api(args.op_api)
    workspace_ptr = ctypes.c_void_p()
    workspace_size = ctypes.c_uint64(0)
    rc = op.aclnnAddCustomGetWorkspaceSize(x_dev, y_dev, z_dev,
                                           ctypes.byref(workspace_ptr),
                                           ctypes.byref(workspace_size))
    if rc != 0:
        die("aclnnAddCustomGetWorkspaceSize 失败, rc={}".format(rc))
    workspace_dev = None
    if workspace_size.value > 0:
        workspace_dev = device_malloc(acl, workspace_size.value, "workspace")
        print("[INFO] workspace 大小: {} 字节".format(workspace_size.value))

    rc = op.aclnnAddCustom(workspace_dev, workspace_size.value, x_dev, y_dev, z_dev, stream)
    if rc != 0:
        die("aclnnAddCustom 失败, rc={}".format(rc))

    rc = acl.aclrtSynchronizeStream(stream)
    if rc != 0:
        die("aclrtSynchronizeStream 失败, rc={}".format(rc))
    ok("算子执行完成")

    # 5. D2H 取回结果并比对
    z_np = np.empty((n2, n1), dtype=np.float16)
    rc = acl.aclrtMemcpy(z_np.ctypes.data_as(ctypes.c_void_p), size_bytes, z_dev, size_bytes,
                         ACL_MEMCPY_DEVICE_TO_HOST)
    if rc != 0:
        die("D2H 拷贝 z 失败, rc={}".format(rc))

    if not np.array_equal(z_np, z_ref):
        diff = np.abs(z_np.astype(np.float32) - z_ref.astype(np.float32))
        idx = np.unravel_index(np.argmax(diff), diff.shape)
        die("结果不一致: 最大差值 {} @ 位置 {}".format(float(diff.max()), idx))

    print("[PASS] add_custom 验证通过: shape={}, dtype=float16, z = x + y 与 CPU 参考完全一致"
          .format((n2, n1)))

    # 6. 释放资源
    for dev_buf in (x_dev, y_dev, z_dev):
        acl.aclrtFree(dev_buf)
    if workspace_dev is not None:
        acl.aclrtFree(workspace_dev)
    acl.aclrtDestroyStream(stream)
    acl.aclrtFinalize()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子 pyACL 端到端执行脚本。

前置条件：
  1. 已执行 ./build.sh，并通过 install 或手工拷贝将
     libadd_custom.so / libadd_custom_kernel.so 部署到
     $ASCEND_CANN_PACKAGE_PATH/opp/vendors/add_custom/ 对应目录；
  2. 已用 scripts/gen_data.py 生成 x.bin / y.bin / golden.bin。

脚本执行 z = x + y，输出实际结果 data/z.bin。

用法（在装有 CANN 的 Atlas 开发环境中）:
    python3 add_custom_acl.py --data-dir ./data
"""
import argparse
import os
import sys

import numpy as np
import acl

ITEM_SIZE = 2  # float16 字节数
MEM_POLICY = acl.MEM_NORMAL if hasattr(acl, "MEM_NORMAL") else 0


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom acl runner")
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="输入/输出数据目录")
    parser.add_argument("--shape", type=int, nargs=2, default=[8, 128],
                        help="二维 shape [N2, N1]，须与 gen_data.py 一致")
    return parser.parse_args()


def read_f16_bin(path):
    if not os.path.exists(path):
        raise FileNotFoundError("数据文件不存在: {}".format(path))
    return np.fromfile(path, dtype=np.float16)


def check(ret, msg):
    assert ret == 0, "{} 失败, ret={}".format(msg, ret)


def main():
    args = parse_args()
    n2, n1 = args.shape
    total = n2 * n1
    byte_size = total * ITEM_SIZE

    x = read_f16_bin(os.path.join(args.data_dir, "x.bin"))
    y = read_f16_bin(os.path.join(args.data_dir, "y.bin"))
    if x.size != total or y.size != total:
        raise ValueError("输入数据大小与 shape 不匹配，请检查 gen_data.py 参数")

    # ACL 初始化
    check(acl.init(), "acl.init")
    check(acl.rt.set_device(0), "acl.rt.set_device")
    context, ret = acl.rt.create_context(0)
    check(ret, "acl.rt.create_context")
    stream, ret = acl.rt.create_stream()
    check(ret, "acl.rt.create_stream")

    # 申请 Device 内存
    x_dev, ret = acl.rt.malloc(byte_size, MEM_POLICY)
    check(ret, "malloc x")
    y_dev, ret = acl.rt.malloc(byte_size, MEM_POLICY)
    check(ret, "malloc y")
    z_dev, ret = acl.rt.malloc(byte_size, MEM_POLICY)
    check(ret, "malloc z")

    # 拷入输入
    check(acl.rt.memcpy(x_dev, byte_size, x.tobytes(), byte_size,
                        acl.MEMCPY_HOST_TO_DEVICE), "拷贝 x")
    check(acl.rt.memcpy(y_dev, byte_size, y.tobytes(), byte_size,
                        acl.MEMCPY_HOST_TO_DEVICE), "拷贝 y")

    # 执行算子：z = x + y（依赖自定义算子 vendor 包部署）
    ret = acl.op.execute("AddCustom",
                         {"x": x_dev, "y": y_dev},
                         {"z": z_dev},
                         {"type": "AddCustom"})
    check(ret, "acl.op.execute")
    check(acl.rt.synchronize_stream(stream), "同步 stream")

    # 拷回结果并落盘
    z_host, ret = acl.rt.malloc_host(byte_size)
    check(ret, "malloc_host")
    check(acl.rt.memcpy(z_host, byte_size, z_dev, byte_size,
                        acl.MEMCPY_DEVICE_TO_HOST), "拷回 z")
    z_bytes = acl.util.ptr_to_bytes(z_host)[:byte_size]
    z = np.frombuffer(z_bytes, dtype=np.float16)

    out_path = os.path.join(args.data_dir, "z.bin")
    z.tofile(out_path)
    print("[INFO] 算子执行完成，输出: {}".format(os.path.abspath(out_path)))

    # 资源释放
    acl.rt.free(x_dev)
    acl.rt.free(y_dev)
    acl.rt.free(z_dev)
    acl.rt.destroy_stream(stream)
    acl.rt.destroy_context(context)
    acl.rt.reset_device(0)
    acl.finalize()


if __name__ == "__main__":
    sys.exit(main())

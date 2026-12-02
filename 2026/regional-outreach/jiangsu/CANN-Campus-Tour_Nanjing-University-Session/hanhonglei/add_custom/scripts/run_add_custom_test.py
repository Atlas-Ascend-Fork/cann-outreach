#!/usr/bin/env python3
# ==============================================================================
# 端到端测试脚本: 通过 ACL 接口调用 add_custom 算子并校验结果
# 用法: python3 run_add_custom_test.py
# 前置条件:
#   1. 已安装 CANN toolkit, 且已通过 build.sh 安装自定义算子包
#   2. 已设置环境变量 source set_env.sh
# ==============================================================================

import numpy as np
import acl

SHAPE = (8, 8)
DTYPE = np.float16


def check_ret(ret, msg):
    if ret != 0:
        raise RuntimeError("{} failed, ret = {}".format(msg, ret))


def main():
    # 1. 初始化 ACL
    ret = acl.init()
    check_ret(ret, "acl.init")
    ret = acl.rt.set_device(0)
    check_ret(ret, "acl.rt.set_device")
    context, _ = acl.rt.create_context(0)
    stream, _ = acl.rt.create_stream()

    # 2. 构造输入/输出数据
    x_host = np.random.uniform(-100, 100, SHAPE).astype(DTYPE)
    y_host = np.random.uniform(-100, 100, SHAPE).astype(DTYPE)
    golden = x_host.astype(np.float32) + y_host.astype(np.float32)

    x_bytes = x_host.tobytes()
    y_bytes = y_host.tobytes()
    z_bytes = bytearray(x_host.nbytes)

    # 3. 申请设备内存
    x_dev, ret = acl.rt.malloc(len(x_bytes), 0)  # 0: ACL_MEM_MALLOC_NORMAL_ONLY
    check_ret(ret, "malloc x")
    y_dev, ret = acl.rt.malloc(len(y_bytes), 0)
    check_ret(ret, "malloc y")
    z_dev, ret = acl.rt.malloc(len(z_bytes), 0)
    check_ret(ret, "malloc z")

    ret = acl.rt.memcpy(x_dev, len(x_bytes), x_bytes, len(x_bytes), 1)  # 1: H2D
    check_ret(ret, "memcpy x")
    ret = acl.rt.memcpy(y_dev, len(y_bytes), y_bytes, len(y_bytes), 1)
    check_ret(ret, "memcpy y")

    # 4. 构造输入 tensor 描述并执行算子
    #    自定义算子包安装后, 可通过 aclopExecuteV2 按 op type "AddCustom" 调用
    from aclop import execute  # acl 单算子执行封装

    ret = execute("AddCustom",
                  [np.frombuffer(x_bytes, dtype=DTYPE).reshape(SHAPE),
                   np.frombuffer(y_bytes, dtype=DTYPE).reshape(SHAPE)],
                  stream)
    if ret is not None:
        out_host = np.asarray(ret).reshape(SHAPE)
        z_actual = out_host.astype(np.float32)
    else:
        # 没有直接返回结果时, 从设备内存拷回
        ret = acl.rt.memcpy(z_bytes, len(z_bytes), z_dev, len(z_bytes), 2)  # 2: D2H
        check_ret(ret, "memcpy z")
        z_actual = np.frombuffer(bytes(z_bytes), dtype=DTYPE).reshape(SHAPE).astype(np.float32)

    # 5. 校验
    max_diff = np.max(np.abs(golden - z_actual))
    print("max diff = {}".format(max_diff))
    ok = max_diff < 0.01
    print("test pass" if ok else "test failed")

    # 6. 释放资源
    acl.rt.free(x_dev)
    acl.rt.free(y_dev)
    acl.rt.free(z_dev)
    acl.rt.destroy_stream(stream)
    acl.rt.destroy_context(context)
    acl.rt.reset_device()
    acl.finalize()

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_add_custom.py
通过 AscendCL 接口加载并运行 add_custom 自定义算子：
1. 读取 x.bin、y.bin 输入数据；
2. 调用编译好的算子执行 z = x + y；
3. 将输出 z 写入 data/z.bin，供 verify_result.py 校验。
"""

import numpy as np
import acl
import os
import sys

DEVICE_ID = 0
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
SHAPE = (2, 8)


def check(ret, msg):
    if ret != 0:
        raise RuntimeError(f"{msg} 失败，错误码 {ret}")


def main():
    om_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "build_out", "add_custom.om")

    ret = acl.init()
    check(ret, "acl.init")
    ret = acl.rt.set_device(DEVICE_ID)
    check(ret, "acl.rt.set_device")
    context, ret = acl.rt.create_context(DEVICE_ID)
    check(ret, "acl.rt.create_context")

    # 加载离线模型
    model_id, ret = acl.mdl.load_from_file(om_path)
    check(ret, "acl.mdl.load_from_file")
    model_desc = acl.mdl.create_desc()
    ret = acl.mdl.get_desc(model_desc, model_id)
    check(ret, "acl.mdl.get_desc")

    x = np.fromfile(os.path.join(DATA_DIR, "x.bin"), dtype=np.float16)
    y = np.fromfile(os.path.join(DATA_DIR, "y.bin"), dtype=np.float16)
    x = x.reshape(SHAPE)
    y = y.reshape(SHAPE)

    x_dev, ret = acl.rt.malloc(x.nbytes, acl.consts.MEM_HBM)
    check(ret, "malloc x")
    y_dev, ret = acl.rt.malloc(y.nbytes, acl.consts.MEM_HBM)
    check(ret, "malloc y")
    z_dev, ret = acl.rt.malloc(x.nbytes, acl.consts.MEM_HBM)
    check(ret, "malloc z")
    ret = acl.rt.memcpy(x_dev, x.nbytes, x.tobytes(), x.nbytes, acl.consts.ACL_MEMCPY_HOST_TO_DEVICE)
    check(ret, "memcpy x")
    ret = acl.rt.memcpy(y_dev, y.nbytes, y.tobytes(), y.nbytes, acl.consts.ACL_MEMCPY_HOST_TO_DEVICE)
    check(ret, "memcpy y")

    dataset = acl.mdl.create_dataset()
    for dev in (x_dev, y_dev, z_dev):
        buf = acl.create_data_buffer(dev, x.nbytes)
        acl.mdl.add_dataset_buffer(dataset, buf)

    ret = acl.mdl.execute(model_id, dataset, dataset)
    check(ret, "acl.mdl.execute")

    z_host, ret = acl.rt.malloc_host(x.nbytes)
    check(ret, "malloc_host")
    ret = acl.rt.memcpy(z_host, x.nbytes, z_dev, x.nbytes, acl.consts.ACL_MEMCPY_DEVICE_TO_HOST)
    check(ret, "memcpy z")
    z = np.frombuffer(acl.util.ptr_to_bytes(z_host), dtype=np.float16).reshape(SHAPE)
    z.tofile(os.path.join(DATA_DIR, "z.bin"))
    print(f"算子执行完成，结果已写入 {DATA_DIR}/z.bin")

    # 资源释放
    acl.destroy_data_buffer(dataset)
    acl.rt.free(x_dev)
    acl.rt.free(y_dev)
    acl.rt.free(z_dev)
    acl.rt.free_host(z_host)
    acl.mdl.unload(model_id)
    acl.destroy_desc(model_desc)
    acl.rt.destroy_context(context)
    acl.rt.reset_device(DEVICE_ID)
    acl.finalize()


if __name__ == "__main__":
    main()

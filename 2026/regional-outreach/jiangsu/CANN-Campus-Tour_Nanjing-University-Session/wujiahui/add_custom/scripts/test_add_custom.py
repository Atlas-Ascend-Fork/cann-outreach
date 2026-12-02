#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子 NPU 精度验证测试脚本
=====================================

用途：在昇腾 NPU 上运行 add_custom 算子，把结果与 CPU（numpy）golden 对比，
      验证逐元素加法 z = x + y 的正确性。

运行前提：
  1. 已安装 NPU 驱动、固件与 CANN 软件包，并执行过 set_env.sh。
  2. 已用 ./build.sh 编译出算子（产物在 build_out/op_api/ 下，
     其中 libcust_opapi.so 即 aclnn 动态库，include/aclnn_add_custom.h 为头文件）。
  3. 本脚本通过 ctypes 直接调用 libcust_opapi.so 里的 aclnn 两阶段接口。
     注意：aclnn 函数的确切形参来自"生成的 aclnn_add_custom.h"，不同 CANN 版本
     可能略有差异，请按你环境里生成的头文件对下方 ADAPT 标注处做微调。

用法：
  python test_add_custom.py
  python test_add_custom.py --shape 1024,1024 --seed 42
"""

import argparse
import ctypes
import os
import sys

import numpy as np

# ---------------- 可调参数 ----------------
DEFAULT_SHAPE = (1024, 1024)   # 2D [N2, N1]
TOL = 1e-2                     # float16 精度下的容差
MAX_ABS = 60000.0              # 生成随机数时的量级上限，避免 float16 溢出(±65504)

# aclTensor 设备数据类型（与 acl/acl_base.h 一致）
ACL_DT_FLOAT16 = 5
# aclTensor 数据格式
ACL_FORMAT_ND = 2
# aclnnStatus 成功值
ACLNN_SUCCESS = 0


class aclTensor(ctypes.Structure):
    """acl/acl_base.h 中 aclTensor 的 ctypes 结构体（字段顺序须与头文件一致）。
    ADAPT: 若你的 CANN 版本 aclTensor 字段有增减，请按头文件调整这里。"""

    _fields_ = [
        ("deviceAddr", ctypes.c_void_p),      # 设备内存地址
        ("shape", ctypes.POINTER(ctypes.c_int64)),  # 各维 shape
        ("numDims", ctypes.c_int32),          # 维数
        ("dataType", ctypes.c_int32),         # 数据类型（ACL_DT_FLOAT16）
        ("format", ctypes.c_int32),           # 数据格式（ACL_FORMAT_ND）
        ("stride", ctypes.POINTER(ctypes.c_int64)),  # 步长
        ("unionIndex", ctypes.c_int32),       # union index
    ]


def build_tensor(device_addr, shape, stream_stride=None):
    """根据 shape 构造一个 aclTensor（2D, float16, ND）。"""
    ndim = len(shape)
    shape_ptr = (ctypes.c_int64 * ndim)(*shape)
    # ND 格式下 stride 从后往前：最后一维 stride=1，依次相乘
    stride = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        stride[i] = stride[i + 1] * shape[i + 1]
    stride_ptr = (ctypes.c_int64 * ndim)(*stride)
    tensor = aclTensor()
    tensor.deviceAddr = device_addr
    tensor.shape = shape_ptr
    tensor.numDims = ndim
    tensor.dataType = ACL_DT_FLOAT16
    tensor.format = ACL_FORMAT_ND
    tensor.stride = stride_ptr
    tensor.unionIndex = 0
    # 防止 shape_ptr / stride_ptr 被 GC（ctypes 会持有，但这里显式挂到 tensor 上更稳）
    tensor._shape_ref = shape_ptr
    tensor._stride_ref = stride_ptr
    return tensor


def load_aclnn_lib():
    """加载 build_out/op_api/lib/libcust_opapi.so，并解析两阶段 aclnn 函数。"""
    here = os.path.dirname(os.path.abspath(__file__))
    so = os.path.normpath(os.path.join(here, "..", "build_out", "op_api", "lib", "libcust_opapi.so"))
    if not os.path.exists(so):
        sys.exit(f"[错误] 未找到 aclnn 动态库: {so}\n请先执行 ./build.sh 编译。")
    lib = ctypes.CDLL(so)

    # ---- aclnnAddCustomGetWorkspaceSize ----
    # ADAPT: 形参顺序以生成的 aclnn_add_custom.h 为准。
    # 常见形式：(x, y, z, *workspaceSize, *opDesc)
    lib.aclnnAddCustomGetWorkspaceSize.argtypes = [
        ctypes.POINTER(aclTensor),   # x
        ctypes.POINTER(aclTensor),   # y
        ctypes.POINTER(aclTensor),   # z
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,             # opDesc
    ]
    lib.aclnnAddCustomGetWorkspaceSize.restype = ctypes.c_int32

    # ---- aclnnAddCustom ----
    # ADAPT: 形参顺序以生成的 aclnn_add_custom.h 为准。
    # 常见形式：(workspace, workspaceSize, opDesc, x, y, z, stream)
    lib.aclnnAddCustom.argtypes = [
        ctypes.c_void_p,             # workspace
        ctypes.c_size_t,             # workspaceSize
        ctypes.c_void_p,             # opDesc
        ctypes.POINTER(aclTensor),   # x
        ctypes.POINTER(aclTensor),   # y
        ctypes.POINTER(aclTensor),   # z
        ctypes.c_void_p,             # aclrtStream
    ]
    lib.aclnnAddCustom.restype = ctypes.c_int32
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default=",".join(map(str, DEFAULT_SHAPE)),
                    help="输入 shape，形如 'N2,N1'（默认 1024,1024）")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")
    args = ap.parse_args()
    shape = tuple(int(v) for v in args.shape.split(","))
    assert len(shape) == 2, "本算子仅支持 2D [N2, N1]"

    # ---- 1. CPU golden ----
    rng = np.random.default_rng(args.seed)
    x_np = (rng.standard_normal(shape) * MAX_ABS).astype(np.float16)
    y_np = (rng.standard_normal(shape) * MAX_ABS).astype(np.float16)
    z_np = x_np + y_np   # golden（float16）

    from acl import aclrt  # CANN python 提供的 acl 绑定
    from acl import acl  # noqa: F401

    ret = acl.init()
    assert ret == 0, f"acl.init failed: {ret}"
    device_id = 0
    ret = aclrt.set_ctx(device_id)
    assert ret == 0, f"set_ctx failed: {ret}"
    stream = aclrt.create_stream()
    assert stream[0] == 0, f"create_stream failed: {stream[0]}"

    total = int(np.prod(shape))
    bytes_ = total * 2  # float16 = 2 字节

    # ---- 2. 分配 host / device 内存 ----
    x_h = ctypes.create_string_buffer(bytes_)
    y_h = ctypes.create_string_buffer(bytes_)
    z_h = ctypes.create_string_buffer(bytes_)
    x_np.tobytes() and ctypes.memmove(x_h, x_np.tobytes(), bytes_)
    ctypes.memmove(y_h, y_np.tobytes(), bytes_)

    def alloc_copy(hbuf):
        m = aclrt.malloc(bytes_)
        assert m[0] == 0, f"malloc failed: {m[0]}"
        aclrt.copy_from_device(m[1], hbuf, bytes_, 0, stream[1])  # host->device
        return m[1]

    x_dev = alloc_copy(x_h)
    y_dev = alloc_copy(y_h)
    z_m = aclrt.malloc(bytes_)
    assert z_m[0] == 0, f"malloc(z) failed: {z_m[0]}"
    z_dev = z_m[1]

    # ---- 3. 构造 aclTensor ----
    tx = build_tensor(x_dev, shape)
    ty = build_tensor(y_dev, shape)
    tz = build_tensor(z_dev, shape)

    lib = load_aclnn_lib()

    # ---- 4. 两阶段调用：GetWorkspaceSize -> Execute ----
    ws_size = ctypes.c_size_t(0)
    op_desc = ctypes.c_void_p()
    r = lib.aclnnAddCustomGetWorkspaceSize(ctypes.byref(tx), ctypes.byref(ty),
                                           ctypes.byref(tz), ctypes.byref(ws_size),
                                           ctypes.byref(op_desc))
    assert r == ACLNN_SUCCESS, f"aclnnAddCustomGetWorkspaceSize failed: {r}"
    print(f"[信息] workspace size = {ws_size.value} 字节")

    ws_dev = None
    if ws_size.value > 0:
        ws_m = aclrt.malloc(ws_size.value)
        assert ws_m[0] == 0, f"malloc(ws) failed: {ws_m[0]}"
        ws_dev = ws_m[1]
    else:
        ws_dev = ctypes.c_void_p(None)

    r = lib.aclnnAddCustom(ws_dev, ws_size.value, op_desc,
                           ctypes.byref(tx), ctypes.byref(ty), ctypes.byref(tz),
                           stream[1])
    assert r == ACLNN_SUCCESS, f"aclnnAddCustom failed: {r}"
    aclrt.synchronize_stream(stream[1])

    # ---- 5. 取回结果并对比 ----
    z_ret = aclrt.copy_to_device(z_h, z_dev, bytes_, 0, stream[1])  # device->host
    aclrt.synchronize_stream(stream[1])
    z_out = np.frombuffer(ctypes.string_at(z_h, bytes_), dtype=np.float16).reshape(shape)

    diff = np.abs(z_out.astype(np.float32) - z_np.astype(np.float32))
    max_err = float(diff.max())
    ok = bool(diff.max() <= TOL)
    print(f"[对比] shape={shape}  max_abs_err={max_err:.6f}  tol={TOL}")
    print("结果:", "PASS ✅" if ok else "FAIL ❌")

    # ---- 6. 清理 ----
    aclrt.free(x_dev)
    aclrt.free(y_dev)
    aclrt.free(z_dev)
    if ws_dev is not None:
        aclrt.free(ws_dev)
    aclrt.destroy_stream(stream[1])
    aclrt.reset_ctx(device_id)
    acl.finalize()

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本
======================

通过 aclnn 单算子 API（算子包生成的 libcust_opapi.so）调用 add_custom 算子进行功能验证：
    1. 随机生成 2D float16 张量 x、y；
    2. 上传到设备内存并创建 aclTensor（格式 ND）；
    3. 调用 aclnnAddCustomGetWorkspaceSize 获取 workspace 大小与 opExecutor；
    4. 调用 aclnnAddCustom 在 NPU 上执行算子，得到 z；
    5. 下载 z 并与 CPU 参考结果 x + y 比对。

前置条件：
    1. 已安装 CANN 并 source 环境变量：
         source /usr/local/Ascend/cann/set_env.sh
    2. 算子包已编译并安装（bash build.sh && ./build_out/custom_opp_*.run）；
    3. 本机存在可用的 Ascend 设备（npu-smi info 可见）；
    4. 已安装 numpy。

用法：
    python3 scripts/test_add_custom.py                            # 使用默认 shape
    python3 scripts/test_add_custom.py --shapes 4x32 16x512 3x7   # 指定 shape（2D，N2xN1）
    python3 scripts/test_add_custom.py --seed 42
"""

import argparse
import ctypes
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# 常量（对应 acl/acl_base.h 中的枚举值）
# ---------------------------------------------------------------------------
ACL_SUCCESS = 0
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 2
ACL_MEMCPY_DEVICE_TO_HOST = 3
ACL_FLOAT16 = 6
ACL_FORMAT_ND = 1


def fail(msg):
    print(f"[FAIL] {msg}")
    sys.exit(1)


def check_ret(ret, action):
    if ret != ACL_SUCCESS:
        fail(f"{action} 失败，返回值: {ret}")


# ---------------------------------------------------------------------------
# 动态库加载
# ---------------------------------------------------------------------------
def _load_lib(lib_name, candidates):
    """按候选路径加载动态库，失败时尝试按库名加载（依赖 LD_LIBRARY_PATH）。"""
    for path in candidates + [lib_name]:
        try:
            return ctypes.CDLL(path), path
        except OSError:
            continue
    fail(f"无法加载动态库 {lib_name}，已尝试路径: {candidates}")


def find_op_package():
    """定位已安装的 add_custom 算子包目录（包含 op_api/lib/libcust_opapi.so）。"""
    candidates = []
    if os.environ.get("ADD_CUSTOM_OPP_PATH"):
        candidates.append(os.environ["ADD_CUSTOM_OPP_PATH"])
    if os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
        candidates.extend(p for p in os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":") if p)
    if os.environ.get("ASCEND_OPP_PATH"):
        candidates.append(os.path.join(os.environ["ASCEND_OPP_PATH"], "vendors", "customize"))
    candidates.append("/usr/local/Ascend/cann/opp/vendors/customize")

    for path in candidates:
        if os.path.isfile(os.path.join(path, "op_api", "lib", "libcust_opapi.so")):
            return path
    fail(
        "未找到已安装的 add_custom 算子包（op_api/lib/libcust_opapi.so）。\n"
        "       请先执行 build.sh 编译，安装 build_out 目录下的 custom_opp_*.run 包，\n"
        "       或通过 ADD_CUSTOM_OPP_PATH 环境变量指定算子包安装目录"
    )


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子 aclnn 单算子 API 功能验证")
    parser.add_argument("--shapes", nargs="*", default=["4x32", "16x512", "3x7", "1x17"],
                        help="测试 shape 列表（2D，N2xN1），默认: 4x32 16x512 3x7 1x17")
    parser.add_argument("--seed", type=int, default=42, help="随机数种子（默认 42）")
    args = parser.parse_args()

    # ---- 加载动态库 ----
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
    if not ascend_home:
        fail("未设置 ASCEND_HOME_PATH，请先执行: source /usr/local/Ascend/cann/set_env.sh")
    acl, acl_path = _load_lib("libascendcl.so",
                              [os.path.join(ascend_home, "lib64", "libascendcl.so")])
    op_path = find_op_package()
    op, op_lib_path = _load_lib("libcust_opapi.so",
                                [os.path.join(op_path, "op_api", "lib", "libcust_opapi.so")])
    print(f"[INFO] AscendCL 库: {acl_path}")
    print(f"[INFO] 算子调用库: {op_lib_path}")

    # ---- acl 运行时接口原型 ----
    acl.aclInit.argtypes = [ctypes.c_char_p]
    acl.aclInit.restype = ctypes.c_int
    acl.aclrtSetDevice.argtypes = [ctypes.c_uint]
    acl.aclrtSetDevice.restype = ctypes.c_int
    acl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
    acl.aclrtMalloc.restype = ctypes.c_int
    acl.aclrtFree.argtypes = [ctypes.c_void_p]
    acl.aclrtFree.restype = ctypes.c_int
    acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    acl.aclrtMemcpy.restype = ctypes.c_int
    acl.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    acl.aclrtCreateStream.restype = ctypes.c_int
    acl.aclrtSynchronizeStream.argtypes = [ctypes.c_void_p]
    acl.aclrtSynchronizeStream.restype = ctypes.c_int
    acl.aclCreateTensor.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ]
    acl.aclCreateTensor.restype = ctypes.c_int
    acl.aclDestroyTensor.argtypes = [ctypes.c_void_p]
    acl.aclDestroyTensor.restype = ctypes.c_int
    acl.aclFinalize.argtypes = []
    acl.aclFinalize.restype = ctypes.c_int

    # ---- aclnn 单算子 API 原型（由算子包自动生成，OpType=AddCustom）----
    op.aclnnAddCustomGetWorkspaceSize.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p),
    ]
    op.aclnnAddCustomGetWorkspaceSize.restype = ctypes.c_int
    op.aclnnAddCustom.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_void_p, ctypes.c_uint64]
    op.aclnnAddCustom.restype = ctypes.c_int

    # ---- 初始化设备 ----
    check_ret(acl.aclInit(b"add_custom_test"), "aclInit")
    check_ret(acl.aclrtSetDevice(0), "aclrtSetDevice")
    stream = ctypes.c_void_p()
    check_ret(acl.aclrtCreateStream(ctypes.byref(stream)), "aclrtCreateStream")

    # ---- 辅助函数 ----
    def malloc_device(size_bytes):
        ptr = ctypes.c_void_p()
        check_ret(acl.aclrtMalloc(ctypes.byref(ptr), size_bytes, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc")
        return ptr

    def create_tensor(dev_ptr, name, shape):
        dims = (ctypes.c_int64 * len(shape))(*shape)
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        strides_arr = (ctypes.c_int64 * len(shape))(*strides)
        tensor = ctypes.c_void_p()
        check_ret(acl.aclCreateTensor(dev_ptr, name.encode(), ACL_FLOAT16, len(shape),
                                      dims, strides_arr, ACL_FORMAT_ND, ctypes.byref(tensor)),
                  "aclCreateTensor")
        return tensor

    # ---- 逐 shape 验证 ----
    passed = 0
    failed = 0
    for idx, spec in enumerate(args.shapes):
        shape = tuple(int(v) for v in spec.lower().split("x"))
        if len(shape) != 2 or any(v <= 0 for v in shape):
            fail(f"非法 shape: {spec}（需要 2D 的 N2xN1，且各维大于 0）")

        n = int(np.prod(shape))
        rng = np.random.default_rng(args.seed + idx)
        x = rng.uniform(-4.0, 4.0, size=shape).astype(np.float16)
        y = rng.uniform(-4.0, 4.0, size=shape).astype(np.float16)
        ref = (x + y).astype(np.float16)

        x_c = np.ascontiguousarray(x)
        y_c = np.ascontiguousarray(y)
        z_host = np.empty(shape, dtype=np.float16)
        z_c = np.ascontiguousarray(z_host)

        # 申请设备内存并 H2D
        x_dev = malloc_device(n * 2)
        y_dev = malloc_device(n * 2)
        z_dev = malloc_device(n * 2)
        check_ret(acl.aclrtMemcpy(x_dev, n * 2, x_c.ctypes.data, n * 2,
                                  ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D(x)")
        check_ret(acl.aclrtMemcpy(y_dev, n * 2, y_c.ctypes.data, n * 2,
                                  ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D(y)")

        # 创建 aclTensor（float16，ND）
        xt = create_tensor(x_dev, "x", shape)
        yt = create_tensor(y_dev, "y", shape)
        zt = create_tensor(z_dev, "z", shape)

        # aclnn 两步调用：GetWorkspaceSize -> 执行
        ws_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p()
        ret = op.aclnnAddCustomGetWorkspaceSize(xt, yt, zt,
                                                ctypes.byref(ws_size), ctypes.byref(executor))
        check_ret(ret, f"aclnnAddCustomGetWorkspaceSize (shape={list(shape)})")

        ws_dev = ctypes.c_void_p()
        if ws_size.value > 0:
            ws_dev = malloc_device(ws_size.value)

        ret = op.aclnnAddCustom(stream, executor, ws_dev, ws_size.value)
        check_ret(ret, f"aclnnAddCustom (shape={list(shape)})")
        check_ret(acl.aclrtSynchronizeStream(stream), "aclrtSynchronizeStream")

        # D2H 并比对
        check_ret(acl.aclrtMemcpy(z_c.ctypes.data, n * 2, z_dev, n * 2,
                                  ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy D2H(z)")
        z = z_host.reshape(shape)
        max_err = float(np.max(np.abs(z.astype(np.float32) - ref.astype(np.float32))))
        ok = bool(np.allclose(z, ref, rtol=2e-3, atol=2e-3))

        # 资源清理
        acl.aclDestroyTensor(xt)
        acl.aclDestroyTensor(yt)
        acl.aclDestroyTensor(zt)
        acl.aclrtFree(x_dev)
        acl.aclrtFree(y_dev)
        acl.aclrtFree(z_dev)
        if ws_size.value > 0:
            acl.aclrtFree(ws_dev)

        if ok:
            passed += 1
            print(f"[PASS] shape={list(shape)}  total={n}  max_abs_err={max_err:.6f}")
        else:
            failed += 1
            print(f"[FAIL] shape={list(shape)}  total={n}  max_abs_err={max_err:.6f}")

    acl.aclFinalize()
    print(f"\n验证结果: 通过 {passed} 个, 失败 {failed} 个")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()

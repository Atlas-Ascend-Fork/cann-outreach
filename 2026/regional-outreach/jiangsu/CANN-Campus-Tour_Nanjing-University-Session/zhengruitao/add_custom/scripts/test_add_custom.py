#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子 aclnn 单算子端到端验证脚本。

通过 ctypes 加载自定义算子包中的 libcust_opapi.so，调用生成的
aclnnAddCustomGetWorkspaceSize / aclnnAddCustom 接口，在昇腾 NPU 上
执行 z = x + y，并与 numpy 结果逐元素比对。

前置条件（需在昇腾环境上）：
  1. 已 source ${ASCEND_TOOLKIT_HOME}/bin/set_env.sh
  2. 已执行 ./build.sh 并安装算子包：./build/custom_opp_*.run
  3. 已导出 LD_LIBRARY_PATH 包含 op_api 库路径与 libascendcl.so 路径

用法：
  python3 test_add_custom.py                     # 缺省 [64, 256]，1 次
  python3 test_add_custom.py --m 128 --n 128     # 自定义形状
  python3 test_add_custom.py --times 3 --device 0 --lib <path/to/libcust_opapi.so>
"""
import argparse
import ctypes
import os
import sys

import numpy as np

# Host 侧 Tiling 分块模型：totalLength 必须为 16384 的整数倍
UNIT_SIZE = 8 * 8 * 2 * 128  # SIMD_NUM_BLOCKS * TILE_NUM * BUFFER_NUM * TILE_LENGTH

ACL_DT_FLOAT16 = 2
ACL_MEMCPY_HOST2DEVICE = 1
ACL_MEMCPY_DEV2HOST = 2


def check(ret, msg):
    """校验 ACL/aclnn 返回码，0 为成功。"""
    if ret != 0:
        print(f"[FAIL] {msg}: retcode={ret}")
        sys.exit(1)


def find_op_lib(user_lib):
    """定位 libcust_opapi.so。"""
    candidates = []
    if user_lib:
        candidates.append(user_lib)
    opp = os.environ.get("ASCEND_OPP_PATH", "")
    if opp:
        candidates.append(os.path.join(
            opp, "vendors", "customize", "op_api", "lib", "libcust_opapi.so"))
    toolkit = os.environ.get("ASCEND_TOOLKIT_HOME", "")
    if toolkit:
        candidates.append(os.path.join(
            toolkit, "opp", "vendors", "customize", "op_api", "lib", "libcust_opapi.so"))
    for path in candidates:
        if os.path.isfile(path):
            return path
    print("[FAIL] libcust_opapi.so not found. Build and install the package "
          "first, or pass --lib <path>.")
    sys.exit(1)


class AclTensor(ctypes.Structure):
    """aclTensor / aclOpExecutor 输入输出张量描述（与 CANN 头文件 acl tensor 布局一致）。"""
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("dataType", ctypes.c_int),
        ("format", ctypes.c_int),
        ("nDimNum", ctypes.c_uint),
        ("nDim", ctypes.c_size_t * 8),
        ("nStrides", ctypes.c_size_t * 8),
    ]


def main():
    parser = argparse.ArgumentParser(description="add_custom aclnn verification")
    parser.add_argument("--m", type=int, default=64, help="N2 (rows)")
    parser.add_argument("--n", type=int, default=256, help="N1 (cols)")
    parser.add_argument("--times", type=int, default=1, help="repeat runs")
    parser.add_argument("--device", type=int, default=0, help="device id")
    parser.add_argument("--lib", type=str, default=None, help="path to libcust_opapi.so")
    parser.add_argument("--rtol", type=float, default=1e-2, help="relative tolerance")
    args = parser.parse_args()

    if (args.m * args.n) % UNIT_SIZE != 0:
        sys.exit(f"[FAIL] total elements ({args.m * args.n}) must be a multiple "
                 f"of {UNIT_SIZE} (tiling constraint).")

    # 1. 初始化 ACL 运行时
    acl = ctypes.CDLL("libascendcl.so")
    check(acl.aclInit(), "aclInit")
    check(acl.aclrtSetDevice(args.device), f"aclrtSetDevice({args.device})")

    # 2. 加载自定义算子库并解析 aclnn 接口
    op_lib = ctypes.CDLL(find_op_lib(args.lib))
    # npu_op_code_gen 依据原型注册（OP_ADD(add_custom)）生成 aclnn 接口；
    # 若符号名不同（如大小写策略差异），请用 nm -D 查看导出名并修改此处。
    get_ws = getattr(op_lib, "aclnnAddCustomGetWorkspaceSize", None)
    run_op = getattr(op_lib, "aclnnAddCustom", None)
    if get_ws is None or run_op is None:
        sys.exit("[FAIL] aclnnAddCustom* symbols not found in libcust_opapi.so "
                 "(check generated aclnn_add_custom.h).")

    # 3. 准备输入数据与设备内存
    m, n = args.m, args.n
    rng = np.random.default_rng(1234)
    x_np = rng.standard_normal((m, n)).astype(np.float16)
    y_np = rng.standard_normal((m, n)).astype(np.float16)
    z_golden = (x_np.astype(np.float32) + y_np.astype(np.float32)).astype(np.float16)
    elem_bytes = x_np.nbytes

    def h2d(np_arr):
        ptr = ctypes.c_void_p()
        check(acl.aclrtMalloc(ctypes.byref(ptr), np_arr.nbytes, 0), "aclrtMalloc")
        check(acl.aclrtMemcpy(ptr, np_arr.nbytes, np_arr.ctypes.data,
                             np_arr.nbytes, ACL_MEMCPY_HOST2DEVICE), "H2D")
        return ptr

    def d2h(ptr, size):
        out = np.empty(size, dtype=np.uint8)
        check(acl.aclrtMemcpy(out.ctypes.data, size, ptr, size, ACL_MEMCPY_DEV2HOST), "D2H")
        return out

    x_ptr, y_ptr = h2d(x_np), h2d(y_np)
    z_ptr = ctypes.c_void_p()
    check(acl.aclrtMalloc(ctypes.byref(z_ptr), elem_bytes, 0), "aclrtMalloc z")

    def make_tensor(ptr, shape):
        t = AclTensor()
        t.data = ptr
        t.dataType = ACL_DT_FLOAT16
        t.format = 0  # FORMAT_ND
        t.nDimNum = len(shape)
        for i, d in enumerate(shape):
            t.nDim[i] = d
            t.nStrides[i] = shape[i] * 2  # float16 = 2 bytes
        return t

    x_t = make_tensor(x_ptr, [m, n])
    y_t = make_tensor(y_ptr, [m, n])
    z_t = make_tensor(z_ptr, [m, n])

    # 4. 循环执行 aclnn 调用并比对
    ws_ptr = ctypes.c_void_p()
    ws_size = ctypes.c_uint64()
    for it in range(args.times):
        check(get_ws(ctypes.byref(x_t), ctypes.byref(y_t), ctypes.byref(z_t),
                     ctypes.byref(ws_size), ctypes.byref(ws_ptr)),
              "aclnnAddCustomGetWorkspaceSize")
        check(run_op(ws_ptr, ws_size, ctypes.byref(x_t), ctypes.byref(y_t),
                     ctypes.byref(z_t), args.device, None),
              "aclnnAddCustom")
        check(acl.aclrtSynchronizeStream(None), "aclrtSynchronizeStream")

        z_out = d2h(z_ptr, elem_bytes).view(np.float16).reshape(m, n)
        if not np.allclose(z_out.astype(np.float32), z_golden.astype(np.float32),
                           rtol=args.rtol, atol=args.rtol, equal_nan=False):
            diff = np.abs(z_out.astype(np.float32) - z_golden.astype(np.float32)).max()
            sys.exit(f"[FAIL] iteration {it}: max abs diff = {diff}")
        print(f"[PASS] iteration {it}: shape=({m},{n}) within rtol={args.rtol}")

    # 5. 清理
    for p in (x_ptr, y_ptr, z_ptr):
        acl.aclrtFree(p)
    acl.aclrtResetDevice(args.device)
    acl.aclFinalize()
    print("[OK] add_custom verification passed.")


if __name__ == "__main__":
    main()

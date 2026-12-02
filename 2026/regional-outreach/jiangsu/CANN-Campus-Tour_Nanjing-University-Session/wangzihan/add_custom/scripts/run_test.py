#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子功能验证脚本（基于 ctypes 直接调用 aclnn C 接口）

验证目标：对同 shape、float16 的输入 x、y，调用构建出的 aclnn 自定义算子
          aclnnAddCustom，检查输出 z 是否等于逐元素加法 x + y。

运行前置条件：
  1. 已加载 CANN 环境变量（source <toolkit>/set_env.sh）；
  2. 已执行 ../build.sh 完成构建，build/ 下生成算子包（含 libcust_opapi.so）；
  3. 机器上已安装 NPU 驱动（npu-smi info 可见设备）；
  4. 安装 numpy（用于 Host 侧参考计算）。

用法：
  python3 scripts/run_test.py [--shape 2,8192] [--device 0]

说明：
  - 本工程 Tiling 固定 NUM_BLOCKS=8、TILE_NUM=8、BUFFER_NUM=2、STATIC_TILE_LENGTH=128，
    要求总元素数 totalLength = 8 * 8 * 2 * 128 = 16384。因此默认 shape 取 [2, 8192]，
    其它满足 N2 * N1 = 16384 的 2 维 shape（如 [4,4096]、[8,2048]）也可使用。
  - aclnn 接口符号名可能随 CANN 版本存在 PascalCase / 下划线两种风格，脚本会自动探测。
"""

import argparse
import ctypes
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 常量：数据类型 / 格式（与 acl 头文件枚举值保持一致）
# ---------------------------------------------------------------------------
ACL_DT_FLOAT16 = 6    # aclDataType: ACL_FLOAT16
ACL_FORMAT_ND = 0     # aclFormat: ACL_FORMAT_ND

ROOT_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT_DIR / "build"

# 需要探测的 aclnn 接口符号名（两种命名风格）
WORKSPACE_SIZE_SYMS = ["aclnnAddCustomGetWorkspaceSize", "aclnn_add_custom_get_workspace_size"]
EXEC_SYMS = ["aclnnAddCustom", "aclnn_add_custom"]


def find_library(root: Path, name: str):
    """在构建目录下递归查找指定名称的 .so 文件。"""
    matches = sorted(root.rglob(name))
    return matches[0] if matches else None


def load_libcl():
    """加载 ACL 运行时库 libascendcl.so。"""
    env = os.environ.get("ASCEND_HOME", "")
    candidates = [
        "libascendcl.so",
    ]
    lib = ctypes.CDLL("libascendcl.so")
    return lib


def main():
    parser = argparse.ArgumentParser(description="add_custom 功能验证")
    parser.add_argument("--shape", default="2,8192", help="输入 shape，格式 N2,N1（默认 2,8192）")
    parser.add_argument("--device", type=int, default=0, help="NPU 设备号（默认 0）")
    args = parser.parse_args()

    n2, n1 = (int(t) for t in args.shape.split(","))
    total = n2 * n1
    print(f"[test] shape = [{n2}, {n1}]  total = {total}  device = {args.device}")
    if total != 16384:
        print("[test] WARN: 当前 Tiling 参数仅支持 total = 16384，"
              "其它规模请先修改 op_host/add_custom.cpp 与 op_kernel/add_custom.cpp 中的切分常量。")

    # ------------------------------------------------------------------
    # 1. 定位并加载库
    # ------------------------------------------------------------------
    if not BUILD_DIR.exists():
        print("[test] ERROR: 未找到 build/ 目录，请先执行 ./build.sh")
        return 1

    opapi = find_library(BUILD_DIR, "libcust_opapi.so")
    if opapi is None:
        print("[test] ERROR: 未在 build/ 下找到 libcust_opapi.so，构建可能失败。")
        return 1
    print(f"[test] 算子接口库: {opapi}")

    try:
        libacl = load_libcl()
        libop = ctypes.CDLL(str(opapi))
    except OSError as e:
        print(f"[test] ERROR: 加载动态库失败: {e}")
        return 1

    # 探测接口符号
    def resolve(lib, names):
        for n in names:
            try:
                return getattr(lib, n)
            except AttributeError:
                continue
        return None

    fn_ws = resolve(libop, WORKSPACE_SIZE_SYMS)
    fn_exec = resolve(libop, EXEC_SYMS)
    if fn_ws is None or fn_exec is None:
        print("[test] ERROR: 未在算子库中找到 aclnnAddCustom 接口，"
              "请确认 CANN 版本生成的接口命名。")
        return 1
    print(f"[test] 接口符号: ws={fn_ws}, exec={fn_exec}")

    # ------------------------------------------------------------------
    # 2. aclTensor 结构体（ctypes 定义）
    #    typedef struct { const int64_t *shape; int64_t dimNum;
    #                     const aclDataType *dataType; const aclFormat *format; } aclTensor;
    # ------------------------------------------------------------------
    class AclTensor(ctypes.Structure):
        _fields_ = [
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("dimNum", ctypes.c_int64),
            ("dataType", ctypes.POINTER(ctypes.c_int)),
            ("format", ctypes.POINTER(ctypes.c_int)),
        ]

    # ------------------------------------------------------------------
    # 3. 初始化 ACL
    # ------------------------------------------------------------------
    rc = libacl.aclrtInit()
    if rc != 0:
        print(f"[test] ERROR: aclrtInit 失败, rc={rc}")
        return 1
    rc = libacl.aclrtSetDevice(args.device)
    if rc != 0:
        print(f"[test] ERROR: aclrtSetDevice({args.device}) 失败, rc={rc}")
        return 1

    stream = ctypes.c_void_p()
    rc = libacl.aclrtCreateStream(ctypes.byref(stream))
    if rc != 0:
        print(f"[test] ERROR: aclrtCreateStream 失败, rc={rc}")
        return 1

    # ------------------------------------------------------------------
    # 4. 构造 Host 参考数据并分配设备内存
    # ------------------------------------------------------------------
    import numpy as np

    dtype = np.float16
    x_host = (np.random.rand(n2, n1) * 2.0 - 1.0).astype(dtype)
    y_host = (np.random.rand(n2, n1) * 2.0 - 1.0).astype(dtype)
    z_ref = (x_host + y_host).astype(dtype)
    byte_size = total * 2  # float16 = 2 bytes

    def malloc(sz):
        ptr = ctypes.c_void_p()
        r = libacl.aclrtMalloc(ctypes.byref(ptr), ctypes.c_size_t(sz), 0)
        if r != 0:
            raise RuntimeError(f"aclrtMalloc 失败, rc={r}")
        return ptr

    x_dev = malloc(byte_size)
    y_dev = malloc(byte_size)
    z_dev = malloc(byte_size)

    # H2D 拷贝输入
    for src, dst in ((x_host, x_dev), (y_host, y_dev)):
        r = libacl.aclrtMemcpy(dst, ctypes.c_size_t(byte_size),
                               src.ctypes.data, ctypes.c_size_t(byte_size), 3)  # 3 = H2D
        if r != 0:
            print(f"[test] ERROR: aclrtMemcpy H2D 失败, rc={r}")
            return 1

    # ------------------------------------------------------------------
    # 5. 构造 aclTensor
    # ------------------------------------------------------------------
    shape_arr = (ctypes.c_int64 * 2)(n2, n1)
    dt_val = ctypes.c_int(ACL_DT_FLOAT16)
    fmt_val = ctypes.c_int(ACL_FORMAT_ND)

    def make_tensor(dev_ptr):
        t = AclTensor()
        t.shape = ctypes.cast(shape_arr, ctypes.POINTER(ctypes.c_int64))
        t.dimNum = 2
        t.dataType = ctypes.cast(ctypes.byref(dt_val), ctypes.POINTER(ctypes.c_int))
        t.format = ctypes.cast(ctypes.byref(fmt_val), ctypes.POINTER(ctypes.c_int))
        t._dev = dev_ptr  # 记录设备地址，供函数调用时使用
        return t

    tx = make_tensor(x_dev)
    ty = make_tensor(y_dev)
    tz = make_tensor(z_dev)

    # ------------------------------------------------------------------
    # 6. 调用 aclnn 接口：查询 workspace -> 执行
    # ------------------------------------------------------------------
    ws_size = ctypes.c_uint64(0)
    # 约定签名：GetWorkspaceSize(x, y, z, &workspaceSize)
    r = fn_ws(tx, ty, tz, ctypes.byref(ws_size))
    if r != 0:
        print(f"[test] WARN: GetWorkspaceSize 返回非 0 (rc={r})，尝试按 0 workspace 执行。")
    print(f"[test] workspace 大小 = {ws_size.value} bytes")

    ws_dev = malloc(ws_size.value if ws_size.value > 0 else 256)

    # 约定签名：Exec(workspace, workspaceSize, x, y, z, stream)
    r = fn_exec(ws_dev, ws_size.value, tx, ty, tz, stream)
    if r != 0:
        print(f"[test] ERROR: 执行算子失败, rc={r}")
        return 1

    # ------------------------------------------------------------------
    # 7. 回读结果并对比
    # ------------------------------------------------------------------
    z_host = np.empty((n2, n1), dtype=dtype)
    r = libacl.aclrtMemcpy(z_host.ctypes.data, ctypes.c_size_t(byte_size),
                           z_dev, ctypes.c_size_t(byte_size), 4)  # 4 = D2H
    if r != 0:
        print(f"[test] ERROR: aclrtMemcpy D2H 失败, rc={r}")
        return 1

    diff = np.abs(z_host.astype(np.float32) - z_ref.astype(np.float32))
    max_err = float(diff.max())
    # float16 逐元素加法，理论误差为 0（相同精度相加）；这里容忍极小的舍入
    ok = bool(max_err <= 1e-2)
    print(f"[test] max_abs_err = {max_err:.6f}")
    print("[test] 结果样例 x[:2], y[:2], z[:2]:")
    print("       x:", x_host.reshape(-1)[:4])
    print("       y:", y_host.reshape(-1)[:4])
    print("       z:", z_host.reshape(-1)[:4])

    # ------------------------------------------------------------------
    # 8. 清理
    # ------------------------------------------------------------------
    libacl.aclrtFree(x_dev)
    libacl.aclrtFree(y_dev)
    libacl.aclrtFree(z_dev)
    libacl.aclrtFree(ws_dev)
    libacl.aclrtSynchronizeDevice()

    if ok:
        print("[test] PASS: add_custom 输出与 x + y 一致。")
        return 0
    else:
        print("[test] FAIL: add_custom 输出与 x + y 不一致。")
        return 2


if __name__ == "__main__":
    sys.exit(main())

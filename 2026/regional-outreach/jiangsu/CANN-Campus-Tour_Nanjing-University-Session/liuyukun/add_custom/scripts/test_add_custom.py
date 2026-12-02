#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_add_custom.py — add_custom 算子功能验证脚本
=================================================

验证自定义算子 add_custom 是否正确计算 z = x + y（逐元素相加）。

前置条件
--------
1. 已安装 CANN 并完成环境变量配置（如 `source set_env.bash`）。
2. 本算子已编译并部署（见工程根目录 build.sh 与 README.md），即
   `$ASCEND_OPP_PATH/vendors/customize/op_api/lib/libcust_opapi.so` 存在。
3. 已安装 numpy。

用法
----
    python scripts/test_add_custom.py

脚本行为
--------
1. 通过 ctypes 加载 ACL 运行时（libascendcl.so）与单算子 API 动态库
   （libcust_opapi.so）；
2. 构造多组 float16、ND 格式的 2 维输入张量（包含元素总数不能被 AI Core
   数整除的尾部场景与极小 shape）；
3. 按两段式接口调用算子：
       aclnnAddCustomGetWorkspaceSize -> aclnnAddCustom
4. 将 NPU 输出与 NumPy 参照实现 `z_ref = x + y`（同为 float16）逐元素比对
   （带浮点容差）；
5. 全部用例通过时输出 `ALL TESTS PASSED` 并以退出码 0 结束，否则输出失败
   详情并以非 0 退出码结束。

说明
----
- aclnn 接口名（aclnnAddCustom / aclnnAddCustomGetWorkspaceSize）由算子原型
  注册自动生成，具体签名以编译产物中的 `aclnn_add_custom.h` 为准；若 CANN
  版本生成的接口与本文档不符，请对照头文件调整 ctypes 原型。
- 脚本固定使用 float16 / ND，与算子原型定义一致。
"""

import ctypes
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# 常量（取值与 CANN acl/aclnn 头文件中的枚举一致）
# ---------------------------------------------------------------------------
ACL_SUCCESS = 0
ACL_FLOAT16 = 23        # aclDataType::DT_FLOAT16
ACL_FORMAT_ND = 1       # aclFormat::FORMAT_ND
ACL_MEM_MALLOC_HUGE_FIRST = 2   # aclMemMallocType
ACL_MEMCPY_HOST_TO_DEVICE = 1   # aclMemcpyType
ACL_MEMCPY_DEVICE_TO_HOST = 2   # aclMemcpyType

DEVICE_ID = 0

# 验证用例：(shape, 说明)。元素总数故意覆盖“可被 AI Core 数整除 / 不可整除 /
# 极小”等场景（Host 侧 Tiling 设置 NUM_BLOCKS = 8）。
TEST_SHAPES = [
    ((128, 128), "常规 2 维，16384 元素"),
    ((256, 64),  "常规 2 维，16384 元素"),
    ((100, 33),  "3300 元素，不能被 8 整除（尾部处理）"),
    ((3, 7),     "21 元素，小 shape"),
    ((2, 2),     "4 元素，小于 AI Core 数（边界）"),
]

RTOL = 1e-2  # float16 相对容差
ATOL = 1e-2  # float16 绝对容差


# ---------------------------------------------------------------------------
# 动态库加载辅助
# ---------------------------------------------------------------------------
def _find_ascend_home():
    """推断 CANN 安装目录（ASCEND_HOME_PATH / ASCEND_HOME / 默认路径）。"""
    for env in ("ASCEND_HOME_PATH", "ASCEND_HOME"):
        val = os.environ.get(env)
        if val and os.path.isdir(val):
            return val
    return "/usr/local/Ascend"


def _library_dirs():
    """收集候选 .so 搜索目录。"""
    dirs = []
    ascend_home = _find_ascend_home()
    for sub in (
        os.path.join(ascend_home, "ascend-toolkit", "latest", "lib64"),
        os.path.join(ascend_home, "ascend-toolkit", "lib64"),
        os.path.join(ascend_home, "tools", "ascend-toolkit", "latest", "lib64"),
    ):
        if os.path.isdir(sub):
            dirs.append(sub)
    opp_path = os.environ.get("ASCEND_OPP_PATH", os.path.join(ascend_home, "opp"))
    dirs.append(os.path.join(opp_path, "vendors", "customize", "op_api", "lib"))
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    dirs.extend([d for d in ld.split(os.pathsep) if d])
    return dirs


def _try_load(names):
    """按候选文件名加载动态库，成功返回 CDLL，否则返回 None。"""
    for d in _library_dirs():
        for name in names:
            path = os.path.join(d, name)
            if os.path.isfile(path):
                try:
                    return ctypes.CDLL(path)
                except OSError as exc:
                    print(f"[warn] 加载 {path} 失败: {exc}", file=sys.stderr)
    return None


def _find_symbol(libs, name):
    """在候选库列表中查找符号，返回函数对象或 None。"""
    for lib in libs:
        if lib is None:
            continue
        try:
            return getattr(lib, name)
        except AttributeError:
            pass
    return None


def _require(libs, name):
    """查找必需符号；缺失时报错退出。"""
    func = _find_symbol(libs, name)
    if func is None:
        print(f"[error] 未找到符号 {name}，请确认 CANN 版本与算子已正确部署。",
              file=sys.stderr)
        sys.exit(2)
    return func


# ---------------------------------------------------------------------------
# aclnn 两段式调用封装
# ---------------------------------------------------------------------------
def _prepare_prototypes(libs):
    """为用到的 C 接口设置 ctypes 原型，返回 (funcs, cleanup_refs)。"""
    funcs = {}

    def get(name):
        f = _require(libs, name)
        funcs[name] = f
        return f

    # --- ACL 运行时（libascendcl.so）---
    f = get("aclrtSetDevice")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_int32]

    f = get("aclrtCreateStream")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    f = get("aclrtMalloc")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]

    f = get("aclrtMemcpy")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                  ctypes.c_size_t, ctypes.c_int]

    f = get("aclrtSynchronizeStream")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p]

    f = get("aclrtFree")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p]

    f = get("aclrtDestroyStream")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p]

    f = get("aclrtResetDevice")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_int32]

    f = get("aclFinalize")
    f.restype = ctypes.c_int
    f.argtypes = []

    # --- aclnn 基础接口（aclCreateTensor / aclDestroyTensor 等）---
    f = get("aclCreateTensor")
    f.restype = ctypes.c_void_p
    f.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32, ctypes.c_int32,
                  ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int32,
                  ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32, ctypes.c_void_p]

    f = get("aclDestroyTensor")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p]

    f = get("aclnnInit")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p]

    f = get("aclnnFinalize")
    f.restype = ctypes.c_int
    f.argtypes = []

    f = get("aclDestroyAclOpExecutor")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p]

    # --- 本算子的两段式接口（libcust_opapi.so，由原型注册自动生成）---
    # aclnnStatus aclnnAddCustomGetWorkspaceSize(
    #     const aclTensor *x, const aclTensor *y, aclTensor *z,
    #     uint64_t *workspaceSize, aclOpExecutor **executor);
    f = get("aclnnAddCustomGetWorkspaceSize")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)]

    # aclnnStatus aclnnAddCustom(
    #     void *workspace, uint64_t workspaceSize,
    #     aclOpExecutor *executor, aclrtStream stream);
    f = get("aclnnAddCustom")
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]

    return funcs


def _check(ret, what):
    if ret != ACL_SUCCESS:
        raise RuntimeError(f"{what} 失败，返回值 = {ret}")


def _make_tensor(funcs, shape, device_ptr, keep):
    """用 aclCreateTensor 构造 ND float16 张量；keep 用于保活宿主数组。"""
    arr = (ctypes.c_int64 * len(shape))(*shape)
    keep.append(arr)
    tensor = funcs["aclCreateTensor"](
        arr, len(shape), ACL_FLOAT16,
        None,            # stride（ND 不需要）
        0,               # offset
        ACL_FORMAT_ND,
        arr,             # storageDims 与 shape 相同
        len(shape),
        ctypes.c_void_p(device_ptr),
    )
    if not tensor:
        raise RuntimeError("aclCreateTensor 失败")
    return tensor


def run_case(funcs, shape, stream):
    """执行单个 shape 的验证用例，返回 (是否通过, 详情字符串)。"""
    n = int(np.prod(shape))
    x_host = np.random.randn(*shape).astype(np.float16)
    y_host = np.random.randn(*shape).astype(np.float16)
    z_host = np.zeros(shape, dtype=np.float16)
    ref = x_host + y_host  # float16 参照实现

    size = n * x_host.itemsize
    keep = [x_host, y_host, z_host]  # 保活，防止 ctypes 期间被 GC

    x_dev = ctypes.c_void_p()
    y_dev = ctypes.c_void_p()
    z_dev = ctypes.c_void_p()
    _check(funcs["aclrtMalloc"](ctypes.byref(x_dev), size, ACL_MEM_MALLOC_HUGE_FIRST),
           "aclrtMalloc(x)")
    _check(funcs["aclrtMalloc"](ctypes.byref(y_dev), size, ACL_MEM_MALLOC_HUGE_FIRST),
           "aclrtMalloc(y)")
    _check(funcs["aclrtMalloc"](ctypes.byref(z_dev), size, ACL_MEM_MALLOC_HUGE_FIRST),
           "aclrtMalloc(z)")
    _check(funcs["aclrtMemcpy"](x_dev, size, x_host.ctypes.data, size,
                                ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D(x)")
    _check(funcs["aclrtMemcpy"](y_dev, size, y_host.ctypes.data, size,
                                ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D(y)")

    t_x = _make_tensor(funcs, shape, x_dev.value, keep)
    t_y = _make_tensor(funcs, shape, y_dev.value, keep)
    t_z = _make_tensor(funcs, shape, z_dev.value, keep)

    try:
        # 第一段接口：计算 workspace 大小并获取 executor
        workspace_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p(None)
        _check(funcs["aclnnAddCustomGetWorkspaceSize"](
            t_x, t_y, t_z,
            ctypes.byref(workspace_size), ctypes.byref(executor)),
            "aclnnAddCustomGetWorkspaceSize")

        workspace_dev = None
        if workspace_size.value > 0:
            workspace_dev = ctypes.c_void_p()
            _check(funcs["aclrtMalloc"](ctypes.byref(workspace_dev),
                                        workspace_size.value,
                                        ACL_MEM_MALLOC_HUGE_FIRST),
                   "aclrtMalloc(workspace)")

        # 第二段接口：执行算子
        _check(funcs["aclnnAddCustom"](
            workspace_dev, workspace_size.value, executor, stream),
            "aclnnAddCustom")
        _check(funcs["aclrtSynchronizeStream"](stream), "aclrtSynchronizeStream")

        if workspace_dev is not None:
            _check(funcs["aclrtFree"](workspace_dev), "aclrtFree(workspace)")

        _check(funcs["aclrtMemcpy"](z_host.ctypes.data, size, z_dev, size,
                                    ACL_MEMCPY_DEVICE_TO_HOST),
               "aclrtMemcpy D2H(z)")

        funcs["aclDestroyTensor"](t_x)
        funcs["aclDestroyTensor"](t_y)
        funcs["aclDestroyTensor"](t_z)
        if executor:
            funcs["aclDestroyAclOpExecutor"](executor)
    finally:
        _check(funcs["aclrtFree"](x_dev), "aclrtFree(x)")
        _check(funcs["aclrtFree"](y_dev), "aclrtFree(y)")
        _check(funcs["aclrtFree"](z_dev), "aclrtFree(z)")

    max_diff = float(np.max(np.abs(z_host.astype(np.float32)
                                   - ref.astype(np.float32)))) if n > 0 else 0.0
    ok = bool(np.allclose(z_host, ref, rtol=RTOL, atol=ATOL))
    detail = f"shape={shape} 元素数={n} 最大绝对差={max_diff:.6f}"
    return ok, detail


def main():
    # 1) 加载动态库
    acl_lib = _try_load(["libascendcl.so"])
    if acl_lib is None:
        print("[error] 未找到 libascendcl.so，请确认已安装 CANN 并配置环境变量"
              "（source set_env.bash）。", file=sys.stderr)
        return 2
    opapi_lib = _try_load(["libcust_opapi.so"])
    if opapi_lib is None:
        print("[error] 未找到 libcust_opapi.so，请先编译并部署本算子"
              "（见 build.sh / README.md），并确认 ASCEND_OPP_PATH 设置正确。",
              file=sys.stderr)
        return 2
    # aclnn 基础接口可能位于独立的 aclnn 基础库中，一并尝试加载
    nn_base_lib = _try_load(["libacl_opbase.so", "libcust_opapi.so"])
    libs = [opapi_lib, nn_base_lib, acl_lib]

    funcs = _prepare_prototypes(libs)

    # 2) 初始化运行环境
    _check(funcs["aclnnInit"](None), "aclnnInit")
    _check(funcs["aclrtSetDevice"](DEVICE_ID), "aclrtSetDevice")
    stream = ctypes.c_void_p(None)
    _check(funcs["aclrtCreateStream"](ctypes.byref(stream)), "aclrtCreateStream")

    # 3) 逐用例验证
    exit_code = 0
    try:
        print(f"开始验证 add_custom（device={DEVICE_ID}，共 {len(TEST_SHAPES)} 个用例）")
        print("-" * 60)
        for shape, desc in TEST_SHAPES:
            try:
                ok, detail = run_case(funcs, shape, stream)
            except RuntimeError as exc:
                ok, detail = False, f"运行异常: {exc}"
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {desc:40s} {detail}")
            if not ok:
                exit_code = 1
        print("-" * 60)
    finally:
        # 4) 释放资源
        funcs["aclrtDestroyStream"](stream)
        funcs["aclrtResetDevice"](DEVICE_ID)
        funcs["aclnnFinalize"]()
        funcs["aclFinalize"]()

    if exit_code == 0:
        print("ALL TESTS PASSED")
    else:
        print("TESTS FAILED")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

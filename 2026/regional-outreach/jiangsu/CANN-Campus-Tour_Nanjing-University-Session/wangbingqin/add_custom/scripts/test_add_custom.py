#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子端到端验证脚本（覆盖对齐与非对齐 2D [N2, N1] float16 用例）。

NPU 模式直接通过 ctypes 加载 AscendCL（libascendcl.so）、基础算子库（libopapi.so）
以及自定义算子单算子 API 库（libcust_opapi.so），调用标准 ACLNN 两段式 C-API：
    1. aclnnAddCustomGetWorkspaceSize
    2. aclnnAddCustom

前置条件（NPU 模式）:
    1. 已运行 `bash build.sh` 并安装生成的 `custom_opp_*.run` 算子包。
    2. 已 source CANN 环境变量，且 LD_LIBRARY_PATH 包含 CANN lib64 与自定义算子 op_api/lib。

用法示例:
    python3 scripts/test_add_custom.py               # 在昇腾 NPU 上执行 ACLNN 端到端验证
    python3 scripts/test_add_custom.py --device 0    # 指定 NPU 设备号
    python3 scripts/test_add_custom.py --cpu-check   # 仅执行本地 NumPy 数学规格自检
"""

import argparse
import ctypes
import os
import sys
from typing import List, Optional, Tuple
import numpy as np

DEFAULT_SHAPES: List[Tuple[int, int]] = [
    (8, 16),      # 最小 32B 对齐 2D 形状
    (128, 256),   # 常规多核多 Tile 形状
    (17, 31),     # 非 32B 对齐尾部形状
    (64, 513),    # 大尺寸非对齐形状
]

# AscendCL / ACLNN 标准枚举常量（与 acl/acl_base.h、acl/acl_rt.h 一致）
ACL_SUCCESS = 0
ACL_ERROR_REPEAT_INITIALIZE = 100002
ACL_FLOAT16 = 1
ACL_FORMAT_ND = 2
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def _find_library(candidates: List[str], fallback_soname: str) -> str:
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return fallback_soname


def _load_cdll_global(lib_name: str, desc: str) -> ctypes.CDLL:
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    try:
        return ctypes.CDLL(lib_name, mode=rtld_global)
    except OSError as exc:
        raise RuntimeError(
            f"加载 {desc}（{lib_name}）失败：{exc}。"
            "请确认已安装 CANN 与自定义算子包，并已正确设置 LD_LIBRARY_PATH。"
        ) from exc


class AclnnAddCustomRunner:
    """封装 AscendCL 运行时初始化、动态库一次性加载及 ACLNN 两段式调用。"""

    def __init__(self, device_id: int = 0, opapi_lib_path: str = "") -> None:
        self.device_id = device_id
        self.opapi_lib_path = opapi_lib_path
        self._acl: Optional[ctypes.CDLL] = None
        self._opapi: Optional[ctypes.CDLL] = None
        self._cust_opapi: Optional[ctypes.CDLL] = None
        self._stream = ctypes.c_void_p(0)
        self._did_acl_init = False
        self._device_set = False

    def __enter__(self) -> "AclnnAddCustomRunner":
        cann_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
        opp_path = os.environ.get("ASCEND_OPP_PATH", os.path.join(cann_home, "opp"))

        acl_lib = _find_library(
            [
                os.path.join(cann_home, "lib64", "libascendcl.so"),
                "/usr/local/Ascend/cann/lib64/libascendcl.so",
            ],
            "libascendcl.so",
        )
        opapi_lib = _find_library(
            [
                os.path.join(cann_home, "lib64", "libopapi.so"),
                "/usr/local/Ascend/cann/lib64/libopapi.so",
            ],
            "libopapi.so",
        )
        cust_lib = _find_library(
            [
                self.opapi_lib_path,
                os.environ.get("ADD_CUSTOM_OPAPI_PATH", ""),
                os.path.join(opp_path, "vendors", "customize", "op_api", "lib", "libcust_opapi.so"),
                "/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/libcust_opapi.so",
                os.path.expanduser("~/Ascend/cann/opp/vendors/customize/op_api/lib/libcust_opapi.so"),
            ],
            "libcust_opapi.so",
        )

        # 一次性加载所需动态库并绑定 C 函数签名
        self._acl = _load_cdll_global(acl_lib, "AscendCL 运行时库")
        self._opapi = _load_cdll_global(opapi_lib, "CANN 基础 OpAPI 库")
        self._cust_opapi = _load_cdll_global(cust_lib, "自定义算子 ACLNN 库")
        self._bind_signatures()

        ret = self._acl.aclInit(None)
        if ret == ACL_SUCCESS:
            self._did_acl_init = True
        elif ret != ACL_ERROR_REPEAT_INITIALIZE:
            raise RuntimeError(f"aclInit 失败，错误码: {ret}")

        try:
            self._check_ret(self._acl.aclrtSetDevice(self.device_id), "aclrtSetDevice")
            self._device_set = True
            self._check_ret(self._acl.aclrtCreateStream(ctypes.byref(self._stream)), "aclrtCreateStream")
        except Exception:
            self.close()
            raise

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _bind_signatures(self) -> None:
        if self._acl is None or self._opapi is None or self._cust_opapi is None:
            raise RuntimeError("ACLNN 动态库未完成加载")

        self._acl.aclInit.argtypes = [ctypes.c_char_p]
        self._acl.aclInit.restype = ctypes.c_int32
        self._acl.aclFinalize.argtypes = []
        self._acl.aclFinalize.restype = ctypes.c_int32
        self._acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
        self._acl.aclrtSetDevice.restype = ctypes.c_int32
        self._acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
        self._acl.aclrtResetDevice.restype = ctypes.c_int32
        self._acl.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._acl.aclrtCreateStream.restype = ctypes.c_int32
        self._acl.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
        self._acl.aclrtDestroyStream.restype = ctypes.c_int32
        self._acl.aclrtSynchronizeStream.argtypes = [ctypes.c_void_p]
        self._acl.aclrtSynchronizeStream.restype = ctypes.c_int32
        self._acl.aclrtMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_int32,
        ]
        self._acl.aclrtMalloc.restype = ctypes.c_int32
        self._acl.aclrtFree.argtypes = [ctypes.c_void_p]
        self._acl.aclrtFree.restype = ctypes.c_int32
        self._acl.aclrtMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int32,
        ]
        self._acl.aclrtMemcpy.restype = ctypes.c_int32

        self._opapi.aclCreateTensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        self._opapi.aclCreateTensor.restype = ctypes.c_void_p
        self._opapi.aclDestroyTensor.argtypes = [ctypes.c_void_p]
        self._opapi.aclDestroyTensor.restype = ctypes.c_int32

        try:
            self._get_ws = self._cust_opapi.aclnnAddCustomGetWorkspaceSize
            self._exec_op = self._cust_opapi.aclnnAddCustom
        except AttributeError as exc:
            raise RuntimeError(
                "libcust_opapi.so 中未找到 aclnnAddCustomGetWorkspaceSize / aclnnAddCustom 符号，"
                "请确认已正确编译并安装 add_custom 算子包。"
            ) from exc

        self._get_ws.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._get_ws.restype = ctypes.c_int32

        self._exec_op.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._exec_op.restype = ctypes.c_int32

    @staticmethod
    def _check_ret(ret: int, api_name: str) -> None:
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"{api_name} 调用失败，错误码: {ret}")

    def run(self, x_np: np.ndarray, y_np: np.ndarray) -> np.ndarray:
        if self._acl is None or self._opapi is None:
            raise RuntimeError("AclnnAddCustomRunner 未初始化，请使用 with 上下文进入")
        x_arr = np.ascontiguousarray(x_np, dtype=np.float16)
        y_arr = np.ascontiguousarray(y_np, dtype=np.float16)
        if x_arr.ndim != 2 or y_arr.shape != x_arr.shape or x_arr.size == 0:
            raise ValueError(f"仅支持非空同形状 2D 张量，当前输入: x={x_arr.shape}, y={y_arr.shape}")

        n2, n1 = x_arr.shape
        nbytes = x_arr.nbytes
        z_arr = np.empty_like(x_arr)

        dims = (ctypes.c_int64 * 2)(n2, n1)
        strides = (ctypes.c_int64 * 2)(n1, 1)

        dev_x = ctypes.c_void_p(0)
        dev_y = ctypes.c_void_p(0)
        dev_z = ctypes.c_void_p(0)
        dev_ws = ctypes.c_void_p(0)
        t_x = ctypes.c_void_p(0)
        t_y = ctypes.c_void_p(0)
        t_z = ctypes.c_void_p(0)

        try:
            self._check_ret(
                self._acl.aclrtMalloc(ctypes.byref(dev_x), nbytes, ACL_MEM_MALLOC_HUGE_FIRST),
                "aclrtMalloc(x)",
            )
            self._check_ret(
                self._acl.aclrtMalloc(ctypes.byref(dev_y), nbytes, ACL_MEM_MALLOC_HUGE_FIRST),
                "aclrtMalloc(y)",
            )
            self._check_ret(
                self._acl.aclrtMalloc(ctypes.byref(dev_z), nbytes, ACL_MEM_MALLOC_HUGE_FIRST),
                "aclrtMalloc(z)",
            )

            self._check_ret(
                self._acl.aclrtMemcpy(
                    dev_x, nbytes, ctypes.c_void_p(x_arr.ctypes.data), nbytes, ACL_MEMCPY_HOST_TO_DEVICE
                ),
                "aclrtMemcpy H2D(x)",
            )
            self._check_ret(
                self._acl.aclrtMemcpy(
                    dev_y, nbytes, ctypes.c_void_p(y_arr.ctypes.data), nbytes, ACL_MEMCPY_HOST_TO_DEVICE
                ),
                "aclrtMemcpy H2D(y)",
            )

            t_x = ctypes.c_void_p(
                self._opapi.aclCreateTensor(dims, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 2, dev_x)
            )
            t_y = ctypes.c_void_p(
                self._opapi.aclCreateTensor(dims, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 2, dev_y)
            )
            t_z = ctypes.c_void_p(
                self._opapi.aclCreateTensor(dims, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 2, dev_z)
            )
            if not (t_x.value and t_y.value and t_z.value):
                raise RuntimeError("aclCreateTensor 返回空指针")

            # ACLNN 两段式接口 Phase 1：获取 workspace 大小与执行器
            ws_size = ctypes.c_uint64(0)
            executor = ctypes.c_void_p(0)
            self._check_ret(
                self._get_ws(t_x, t_y, t_z, ctypes.byref(ws_size), ctypes.byref(executor)),
                "aclnnAddCustomGetWorkspaceSize",
            )

            if ws_size.value > 0:
                self._check_ret(
                    self._acl.aclrtMalloc(ctypes.byref(dev_ws), ws_size.value, ACL_MEM_MALLOC_HUGE_FIRST),
                    "aclrtMalloc(workspace)",
                )

            # ACLNN 两段式接口 Phase 2：下发算子执行并同步 Stream
            self._check_ret(
                self._exec_op(dev_ws, ws_size.value, executor, self._stream),
                "aclnnAddCustom",
            )
            self._check_ret(self._acl.aclrtSynchronizeStream(self._stream), "aclrtSynchronizeStream")

            self._check_ret(
                self._acl.aclrtMemcpy(
                    ctypes.c_void_p(z_arr.ctypes.data), nbytes, dev_z, nbytes, ACL_MEMCPY_DEVICE_TO_HOST
                ),
                "aclrtMemcpy D2H(z)",
            )
            return z_arr
        finally:
            for tensor_handle in (t_z, t_y, t_x):
                if tensor_handle.value:
                    self._opapi.aclDestroyTensor(tensor_handle)
            for dev_ptr in (dev_ws, dev_z, dev_y, dev_x):
                if dev_ptr.value:
                    self._acl.aclrtFree(dev_ptr)

    def close(self) -> None:
        if self._acl is not None:
            if self._stream.value:
                self._acl.aclrtDestroyStream(self._stream)
                self._stream = ctypes.c_void_p(0)
            if self._device_set:
                self._acl.aclrtResetDevice(self.device_id)
                self._device_set = False
            if self._did_acl_init:
                self._acl.aclFinalize()
                self._did_acl_init = False


def cpu_reference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end ACLNN verification for add_custom operator.")
    parser.add_argument(
        "--cpu-check",
        action="store_true",
        help="Run CPU reference sanity check only without requiring an Ascend NPU",
    )
    parser.add_argument("--device", type=int, default=0, help="Ascend NPU device ID (default: 0)")
    parser.add_argument(
        "--opapi-lib",
        type=str,
        default="",
        help="Optional explicit path to libcust_opapi.so",
    )
    parser.add_argument("--rtol", type=float, default=1e-3, help="Relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-3, help="Absolute tolerance")
    args = parser.parse_args()

    rng = np.random.default_rng(2026)

    if args.cpu_check:
        all_passed = True
        for n2, n1 in DEFAULT_SHAPES:
            x = rng.uniform(-5.0, 5.0, size=(n2, n1)).astype(np.float16)
            y = rng.uniform(-5.0, 5.0, size=(n2, n1)).astype(np.float16)
            golden = cpu_reference(x, y)
            result = (x + y).astype(np.float16)
            ok = bool(
                np.allclose(
                    result.astype(np.float32),
                    golden.astype(np.float32),
                    rtol=args.rtol,
                    atol=args.atol,
                )
            )
            max_abs = float(np.max(np.abs(result.astype(np.float32) - golden.astype(np.float32))))
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag}][CPU-CHECK] shape=[{n2}, {n1}], dtype=float16, format=ND, max_abs_err={max_abs:.6e}")
            all_passed = all_passed and ok
        return 0 if all_passed else 1

    try:
        with AclnnAddCustomRunner(device_id=args.device, opapi_lib_path=args.opapi_lib) as runner:
            all_passed = True
            for n2, n1 in DEFAULT_SHAPES:
                x = rng.uniform(-5.0, 5.0, size=(n2, n1)).astype(np.float16)
                y = rng.uniform(-5.0, 5.0, size=(n2, n1)).astype(np.float16)
                golden = cpu_reference(x, y)
                result = runner.run(x, y)

                ok = bool(
                    np.allclose(
                        result.astype(np.float32),
                        golden.astype(np.float32),
                        rtol=args.rtol,
                        atol=args.atol,
                    )
                )
                max_abs = float(np.max(np.abs(result.astype(np.float32) - golden.astype(np.float32))))
                tag = "PASS" if ok else "FAIL"
                print(f"[{tag}][NPU-ACLNN] shape=[{n2}, {n1}], dtype=float16, format=ND, max_abs_err={max_abs:.6e}")
                all_passed = all_passed and ok
            return 0 if all_passed else 1
    except Exception as exc:
        print(f"[FAIL][NPU-ACLNN] 验证执行失败: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

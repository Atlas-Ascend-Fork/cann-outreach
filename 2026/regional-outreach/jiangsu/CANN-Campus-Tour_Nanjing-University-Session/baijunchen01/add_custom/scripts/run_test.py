#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子验证脚本。

前置条件：
1. 已按 README 编译并将算子包安装到 CANN（./build/custom_opp_*.run）。
2. 已设置 CANN 环境变量，且 LD_LIBRARY_PATH 包含自定义算子 op_api 库路径。
3. 已安装 torch 与 torch_npu。

脚本流程：构造 2 维 [N2, N1] float16 张量，在 NPU 上调用 add_custom 算子，
与 CPU 参考结果逐项比对，输出 PASS/FAIL。
"""

import os
import sys

import numpy as np

N2, N1 = 4, 8  # 2 维形状 [N2, N1]

OP_API_LIB = "libcust_opapi.so"


def _find_opapi_lib():
    """在常见部署路径下查找自定义算子 op_api 动态库。"""
    candidates = [
        os.environ.get("ADD_CUSTOM_OPAPI_PATH", ""),
        "/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/" + OP_API_LIB,
        os.path.expanduser("~/Ascend/cann/opp/vendors/customize/op_api/lib/" + OP_API_LIB),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def reference_add(x, y):
    """CPU 参考实现：逐元素相加。"""
    return (x + y).astype(np.float16)


def run_npu_op(x_np, y_np):
    """在 NPU 上调用 add_custom 算子，返回输出 numpy 数组。

    优先使用 torch_npu；若 torch_npu 不可用，则报错提示先安装算子包与环境。
    """
    import torch
    import torch_npu  # noqa: F401  # noqa: F401  # pylint: disable=unused-import

    x = torch.from_numpy(x_np).to("npu")
    y = torch.from_numpy(y_np).to("npu")

    lib = _find_opapi_lib()
    if lib is None:
        raise RuntimeError(
            "未找到 %s，请先编译并安装算子包，或通过 ADD_CUSTOM_OPAPI_PATH 指定库路径" % OP_API_LIB
        )

    # torch_npu 加载自定义算子库后，可通过 aclnn 单算子接口调用
    torch.ops.load_library(lib)
    z = torch.ops.aten_add_custom(x, y) if hasattr(torch.ops, "aten_add_custom") else None
    if z is None:
        raise RuntimeError("自定义算子未注册到 torch，请确认算子包已正确安装")

    return z.cpu().numpy()


def main():
    np.random.seed(0)
    x = np.random.uniform(-1, 1, (N2, N1)).astype(np.float16)
    y = np.random.uniform(-1, 1, (N2, N1)).astype(np.float16)

    golden = reference_add(x, y)
    try:
        result = run_npu_op(x, y)
    except Exception as e:  # pylint: disable=broad-except
        print("调用 add_custom 失败: %s" % e)
        return 1

    if np.allclose(result.astype(np.float32), golden.astype(np.float32), rtol=1e-3, atol=1e-3):
        print("PASS: add_custom 结果与参考一致, shape = [%d, %d]" % (N2, N1))
        return 0
    print("FAIL: add_custom 结果与参考不一致")
    print("golden:", golden)
    print("result:", result)
    return 1


if __name__ == "__main__":
    sys.exit(main())

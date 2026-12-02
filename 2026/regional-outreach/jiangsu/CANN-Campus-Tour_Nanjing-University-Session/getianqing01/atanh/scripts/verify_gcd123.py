#!/usr/bin/env python3
"""gcd123 算子功能验证脚本（需在装有 CANN 的昇腾环境下运行）。

前置条件:
  1. 已通过工程根目录的 build.sh 编译，并用 build 下的 .run 包完成算子部署；
  2. 环境已 source CANN 的 setenv.bash，且 LD_LIBRARY_PATH 已包含
     部署后的单算子 API 库路径（vendors/customize/op_api/lib）。

用法:
  python3 scripts/verify_gcd123.py

脚本按 aclnn 方式调用 gcd123，覆盖 [2,3,1,4] x [1,3,2,4] 的 Broadcast 场景，
并与 numpy 参考实现逐元素比对，全部一致则输出 PASS。
"""
import numpy as np
import torch
import torch_npu  # noqa: F401  初始化 NPU

import acl  # AscendCL Python 绑定（随 CANN 安装提供）


def gcd_reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐元素欧几里得 GCD 参考实现（广播语义，先取绝对值）。"""
    a = np.abs(a).astype(np.int64)
    b = np.abs(b).astype(np.int64)
    a, b = np.broadcast_arrays(a, b)
    a = a.copy()
    b = b.copy()
    while np.any(b != 0):
        t = np.where(b != 0, a % b, a)
        a = np.where(b != 0, b, a)
        b = np.where(b != 0, t, np.zeros_like(b))
    return a.astype(np.float16)


def main() -> None:
    # self 与 other 满足 Broadcast 关系
    self_np = np.random.randint(0, 1000, size=(2, 3, 1, 4)).astype(np.float16)
    other_np = np.random.randint(1, 100, size=(1, 3, 2, 4)).astype(np.float16)
    expect = gcd_reference(self_np, other_np)
    assert expect.shape == (2, 3, 2, 4)

    # 经 aclnn 单算子 API 调用（部署后由头文件 aclnn_gcd123.h 提供）
    import aclnn_gcd123  # 部署后算子包 op_api 目录提供的调用接口

    out = aclnn_gcd123.run(
        torch.from_numpy(self_np).npu(),
        torch.from_numpy(other_np).npu(),
    )
    actual = out.cpu().numpy().astype(np.float16)

    if np.array_equal(actual, expect):
        print(f"PASS: shape={actual.shape}, 输出与参考实现一致")
    else:
        diff = np.argwhere(actual != expect)
        print(f"FAIL: {len(diff)} 处不一致，例如 {diff[:5].tolist()}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

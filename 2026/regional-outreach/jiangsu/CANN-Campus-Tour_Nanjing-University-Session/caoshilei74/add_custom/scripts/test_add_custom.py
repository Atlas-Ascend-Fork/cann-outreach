#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""add_custom 算子功能验证脚本

功能:
    在 Ascend NPU 上调用 AddCustom 算子 (z = x + y)，
    并与 CPU 参考结果逐元素比对，验证算子计算正确性。

前置条件:
    1. 已执行 bash build.sh 完成编译;
    2. 已执行 bash scripts/package.sh 生成自定义算子包;
    3. 已设置自定义算子路径环境变量:
           export ASCEND_CUSTOM_OPP_PATH=<算子包目录>
    4. 已安装与 CANN 版本匹配的 torch 与 torch_npu。

运行方式:
    python3 scripts/test_add_custom.py
    python3 scripts/test_add_custom.py --shape 2 512 --device 0
"""

import argparse
import os
import sys

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 算子功能验证脚本")
    parser.add_argument("--shape", type=int, nargs=2, default=[2, 512], metavar=("N2", "N1"),
                        help="输入张量 Shape [N2, N1]，默认 2 512")
    parser.add_argument("--device", type=int, default=0, help="NPU 设备编号，默认 0")
    return parser.parse_args()


def main():
    args = parse_args()
    n2, n1 = args.shape
    device = "npu:{}".format(args.device)

    # 检查自定义算子路径
    if not os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
        print("[WARN] 未设置 ASCEND_CUSTOM_OPP_PATH，自定义算子可能无法加载。")
        print("       请先执行 bash scripts/package.sh，然后:")
        print("       export ASCEND_CUSTOM_OPP_PATH=<算子包目录>")

    try:
        import torch_npu  # noqa: F401  导入 torch_npu 以注册 NPU 后端
    except ImportError:
        print("[ERROR] 未安装 torch_npu，请先安装与 CANN 版本匹配的 torch_npu。")
        return 1

    print("=" * 50)
    print("add_custom 算子功能验证")
    print("Shape: [{} x {}], dtype: float16, 数据格式: ND".format(n2, n1))
    print("Device: {}".format(device))
    print("=" * 50)

    # 1. 构造输入张量 (fp16, ND)
    x = torch.randn([n2, n1], dtype=torch.float16)
    y = torch.randn([n2, n1], dtype=torch.float16)

    # CPU 参考结果
    ref = x + y

    # 2. 迁移到 NPU
    x_npu = x.to(device)
    y_npu = y.to(device)

    # 3. 调用自定义算子
    try:
        z_npu = torch.ops.add_custom(x_npu, y_npu)
    except (AttributeError, RuntimeError) as e:
        print("[ERROR] 调用算子 AddCustom 失败: {}".format(e))
        print("请确认:")
        print("  1. 已执行 bash build.sh 编译成功;")
        print("  2. 已执行 bash scripts/package.sh 打包;")
        print("  3. 已设置 ASCEND_CUSTOM_OPP_PATH 并在设置后重启 Python 进程;")
        print("  4. torch_npu 与 CANN 版本匹配。")
        return 1

    # 4. 结果回传 CPU 并比对 (fp16 容差)
    z = z_npu.cpu().float()
    ref_f = ref.float()
    max_diff = (z - ref_f).abs().max().item()
    passed = torch.allclose(z, ref_f, rtol=1e-3, atol=1e-2)

    print("最大绝对误差: {}".format(max_diff))
    if passed:
        print("验证结果: PASS")
        print("=" * 50)
        return 0

    print("验证结果: FAIL")
    print("=" * 50)
    return 1


if __name__ == "__main__":
    sys.exit(main())

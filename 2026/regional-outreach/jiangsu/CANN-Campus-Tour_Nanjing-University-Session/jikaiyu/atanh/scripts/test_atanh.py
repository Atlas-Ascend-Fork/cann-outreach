#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
atanh 算子端到端验证脚本
前置条件：
  1. 已执行 bash build.sh 完成算子编译，产物位于 dist/ 目录；
  2. 已安装 torch 与 torch_npu，并在昇腾环境上运行；
  3. 已通过 scripts/gen_data.py 生成测试数据（本脚本会自动调用）。
验证方法：加载编译得到的 host 侧 so，在 NPU 上执行 atanh，
与 numpy golden 结果对比（float16 容差 1e-2）。
"""
import os
import sys
import subprocess
import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CUR_DIR)
DATA_DIR = os.path.join(CUR_DIR, "data")
SO_PATH = os.path.join(PROJ_DIR, "dist", "libatanh.so")
SHAPE = [4, 4, 4, 4]
RTOL = 1e-2  # float16 容差


def gen_data():
    print(">>> 生成测试数据 ...")
    subprocess.check_call([sys.executable, os.path.join(CUR_DIR, "gen_data.py")]
                          + [str(v) for v in SHAPE])


def run_operator():
    print(">>> 在 NPU 上执行 atanh 算子 ...")
    import torch
    import torch_npu  # noqa: F401  初始化 NPU 环境

    torch.ops.load_library(SO_PATH)

    x = np.fromfile(os.path.join(DATA_DIR, "input", "x.bin"), dtype=np.float16)
    x = x.reshape(SHAPE)
    x_npu = torch.from_numpy(x).to("npu")

    y = torch.ops.atanh(x_npu)
    torch.npu.synchronize()

    y.cpu().numpy().tofile(os.path.join(DATA_DIR, "output", "y.bin"))


def verify():
    print(">>> 对比算子输出与 golden 数据 ...")
    y = np.fromfile(os.path.join(DATA_DIR, "output", "y.bin"), dtype=np.float16)
    golden = np.fromfile(os.path.join(DATA_DIR, "golden", "y.bin"), dtype=np.float16)
    if y.size != golden.size:
        print("验证失败：输出元素个数 %d 与 golden %d 不一致" % (y.size, golden.size))
        return 1
    diff = np.abs(y.astype(np.float32) - golden.astype(np.float32))
    ok = np.all(diff <= RTOL)
    if ok:
        print("验证通过：输出与 golden 最大误差 %.6f (rtol=%.1e)" % (diff.max(), RTOL))
        return 0
    print("验证失败：最大误差 %.6f 超过容差 %.1e" % (diff.max(), RTOL))
    return 1


if __name__ == "__main__":
    if not os.path.exists(SO_PATH):
        print("错误：未找到编译产物 %s，请先执行 bash build.sh" % SO_PATH)
        sys.exit(1)
    gen_data()
    run_operator()
    sys.exit(verify())

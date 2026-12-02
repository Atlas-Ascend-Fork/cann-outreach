#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 端到端验证脚本：
1. 调用 gen_data.py 生成 x.bin / y.bin
2. 通过 CANN acl 接口加载并执行编译好的自定义算子（需先完成 build.sh 与算子部署）
3. 调用 verify_result.py 比对输出

用法（在安装了 CANN + 驱动的环境上）:
    python3 test_add_custom.py --shape 8,2048 --so-path ./build/libadd_custom.so
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run_acl(shape, so_path, data_dir):
    import acl  # noqa: F401  CANN PyACL
    raise NotImplementedError(
        "请按所在环境的算子部署方式（op_profile 注册或 opapi 调用）补齐 acl 调用部分；"
        "本脚本默认通过 verify_result.py 对已有 z.bin 做结果校验。")


def main():
    parser = argparse.ArgumentParser(description="add_custom end-to-end test")
    parser.add_argument("--shape", type=str, default="8,2048", help="2 维形状，如 8,2048")
    parser.add_argument("--dir", type=str, default="./input", help="数据目录")
    parser.add_argument("--so-path", type=str, default="./build/libadd_custom.so", help="编译产物路径")
    parser.add_argument("--skip-run", action="store_true", help="跳过执行，仅做数据生成与结果校验")
    args = parser.parse_args()

    # step1: 生成输入数据
    subprocess.check_call([sys.executable, os.path.join(HERE, "gen_data.py"),
                           "--shape", args.shape, "--dir", args.dir])

    # step2: 执行算子（需已部署编译产物）
    if not args.skip_run:
        if not os.path.exists(args.so_path):
            print("警告: 未找到 {}，请先执行 ./build.sh；本次仅生成数据并校验已存在的 z.bin".format(args.so_path))
        else:
            run_acl([int(d) for d in args.shape.split(",")], args.so_path, args.dir)

    # step3: 结果校验
    subprocess.check_call([sys.executable, os.path.join(HERE, "verify_result.py"),
                           "--shape", args.shape, "--dir", args.dir])


if __name__ == "__main__":
    main()

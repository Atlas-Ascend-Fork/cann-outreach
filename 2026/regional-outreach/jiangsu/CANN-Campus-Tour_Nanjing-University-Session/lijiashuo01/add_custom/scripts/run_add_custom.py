#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_add_custom.py —— 端到端运行 add_custom 算子并验证结果
前置条件:
  1. 已通过 build.sh 编译出自定义算子包, 并以 root 执行生成的 custom_opp_*.run 安装;
  2. 已 source CANN set_env.sh 与算子包 set_env.sh;
  3. 在 scripts 目录下执行: python run_add_custom.py
"""
import os
import subprocess
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SHAPE = (8, 16)  # [N2, N1]

def main():
    os.chdir(SCRIPT_DIR)

    # 1. 生成输入与金标数据
    subprocess.check_call(
        [sys.executable, "gen_data.py", str(SHAPE[0]), str(SHAPE[1])])

    # 2. 调用算子执行二进制 (由工程编译产出, 位于 build_out)
    #    add_custom_test <x.bin> <y.bin> <z.bin>
    test_bin = os.path.join("..", "build_out", "add_custom_test")
    if not os.path.exists(test_bin):
        print("[ERROR] 未找到可执行文件, 请先执行: bash build.sh")
        return 1
    subprocess.check_call([test_bin, "x.bin", "y.bin", "z.bin"])

    # 3. 验证结果
    ret = subprocess.check_call(
        [sys.executable, "verify_result.py", "1e-3"])
    return ret

if __name__ == "__main__":
    sys.exit(main())

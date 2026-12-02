#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键验证脚本：生成数据 -> 运行算子（在装有 CANN 的 NPU 环境执行）-> 对比结果。

用法:
    python run_add_custom.py            # 默认 shape [8, 2048]
    python run_add_custom.py 4 4096     # 自定义 shape [N2, N1]

依赖: CANN Toolkit 环境 (需先 source set_env.sh)，ascend_testutils 或直接调
用二进制可执行 add_custom（由 build.sh 编译生成于 build/ 目录）。
"""
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = SCRIPT_DIR


def run(cmd):
    print('+ ' + ' '.join(cmd))
    ret = subprocess.call(cmd, cwd=WORK_DIR)
    if ret != 0:
        sys.exit(f'command failed: {" ".join(cmd)}')


def main():
    args = sys.argv[1:]
    n2 = int(args[0]) if len(args) > 0 else 8
    n1 = int(args[1]) if len(args) > 1 else 2048
    shape_args = [str(n2), str(n1)]

    run(['python3', 'gen_data.py'] + shape_args + [WORK_DIR])

    exe = os.path.join(os.path.dirname(WORK_DIR), 'build', 'add_custom')
    run([exe, os.path.join(WORK_DIR, 'x.bin'),
         os.path.join(WORK_DIR, 'y.bin'),
         os.path.join(WORK_DIR, 'z.bin')] + shape_args)

    run(['python3', 'verify_result.py',
         os.path.join(WORK_DIR, 'z.bin'),
         os.path.join(WORK_DIR, 'golden.npy')] + shape_args)
    print('add_custom verify done.')


if __name__ == '__main__':
    main()

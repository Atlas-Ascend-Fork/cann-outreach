#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子端到端验证脚本：
1. 生成输入数据
2. 调用 acl 执行算子（依赖已编译部署的算子工程与 acl_exec_demo 或 msOpGen/St等运行方式）
3. 校验结果

用法： python3 scripts/run_test.py [N2 N1]
"""

import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

N2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
N1 = int(sys.argv[2]) if len(sys.argv) > 2 else 16


def main():
    print("== add_custom test ==")
    # 1. 生成测试数据
    subprocess.check_call([sys.executable, os.path.join(BASE_DIR, "gen_data.py"),
                           str(N2), str(N1)])

    # 2. 若存在本地产物，则跳过；正常流程使用 build.sh 编译后经 acl 执行
    print("please build the project first: ./build.sh")
    print("then run the operator executable to produce output/z.bin")

    # 3. 校验
    if os.path.exists(os.path.join(ROOT_DIR, "output", "z.bin")):
        subprocess.check_call([sys.executable, os.path.join(BASE_DIR, "verify_result.py"),
                               str(N2), str(N1)])
    else:
        print("[WARN] output/z.bin not found, run the operator first.")


if __name__ == "__main__":
    main()

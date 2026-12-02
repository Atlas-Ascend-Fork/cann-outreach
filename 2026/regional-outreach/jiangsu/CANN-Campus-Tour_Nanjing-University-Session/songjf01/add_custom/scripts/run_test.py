#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子端到端验证脚本。

前置条件 (按顺序):
  1. 已加载 CANN 环境变量:  source /usr/local/Ascend/cann/set_env.sh
  2. 已编译算子:            ./build.sh
  3. 已部署算子:            bash scripts/deploy.sh   (或 sh build/custom_opp_*.run)

脚本流程:
  1. 定位 CANN 头文件/库路径与自定义算子包 (op_api) 部署路径;
  2. 编译 scripts/test_aclnn.cpp 得到验证可执行文件;
  3. 运行验证程序: 对多组 2D fp16 shape 调用 aclnnAddCustom，
     将 NPU 输出与 Host 侧参考值逐元素比对;
  4. 验证程序输出 "test pass" 且退出码为 0 时，本脚本以 0 退出。

用法:
  python3 scripts/run_test.py [--cann-path /usr/local/Ascend/cann] [--device-id 0] [--vendor customize]
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys

# 与 CMakeLists.txt 中 vendor_name 保持一致
DEFAULT_VENDOR = "customize"


def fail(msg):
    print("[run_test] 错误: {}".format(msg), file=sys.stderr)
    sys.exit(1)


def first_existing(candidates, what):
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    fail("找不到{}，已尝试: {}".format(what, candidates))


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子验证脚本")
    parser.add_argument("--cann-path",
                        default=os.environ.get("ASCEND_CANN_PACKAGE_PATH", "/usr/local/Ascend/cann"),
                        help="CANN 软件包安装路径 (默认: 环境变量 ASCEND_CANN_PACKAGE_PATH 或 /usr/local/Ascend/cann)")
    parser.add_argument("--device-id", type=int, default=0, help="设备 id (默认 0)")
    parser.add_argument("--vendor", default=DEFAULT_VENDOR, help="算子包厂商名称 (默认 customize)")
    args = parser.parse_args()

    if platform.system() != "Linux":
        fail("昇腾算子验证仅在 Linux 环境下运行。")

    cann = args.cann_path
    if not os.path.isdir(cann):
        fail("CANN 路径不存在: {}".format(cann))

    # 1. CANN 头文件 / 库路径 (兼容新旧两种目录布局)
    cann_include = first_existing([os.path.join(cann, "include"),
                                   os.path.join(cann, "toolkit", "include")], "CANN 头文件目录")
    cann_lib = first_existing([os.path.join(cann, "lib64"),
                               os.path.join(cann, "toolkit", "lib64")], "CANN lib64 目录")

    # 2. 自定义算子包部署目录
    opp_path = os.environ.get("ASCEND_OPP_PATH", "")
    if not opp_path:
        fail("未设置环境变量 ASCEND_OPP_PATH，请先加载 CANN 环境: source /usr/local/Ascend/cann/set_env.sh")
    vendor_dir = os.path.join(opp_path, "vendors", args.vendor)
    op_api_include = os.path.join(vendor_dir, "op_api", "include")
    op_api_lib = os.path.join(vendor_dir, "op_api", "lib")
    if not os.path.isdir(op_api_include) or not os.path.isdir(op_api_lib):
        fail("未找到已部署的自定义算子包 (缺少 {})，请先部署: bash scripts/deploy.sh".format(vendor_dir))

    aclnn_header = os.path.join(op_api_include, "aclnn_add_custom.h")
    if not os.path.isfile(aclnn_header):
        fail("缺少 {}，请确认 add_custom 算子包已正确部署。".format(aclnn_header))

    # 3. 编译验证程序
    gxx = shutil.which("g++") or shutil.which("gcc")
    if gxx is None:
        fail("未找到 g++，请先安装 GCC (>= 7.5)。")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(script_dir, "test_aclnn.cpp")
    out_bin = os.path.join(script_dir, "add_custom_test")

    cmd = [gxx, "-std=c++17", "-O2", "-o", out_bin, src,
           "-I" + cann_include,
           "-I" + op_api_include,
           "-L" + cann_lib,
           "-L" + op_api_lib,
           "-lcust_opapi", "-lnnopbase", "-lacl_rt"]
    print("[run_test] 编译验证程序: " + " ".join(cmd))
    if subprocess.call(cmd) != 0:
        fail("验证程序编译失败")

    # 4. 运行验证程序
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [op_api_lib, cann_lib, env.get("LD_LIBRARY_PATH", "")])
    run_cmd = [out_bin, str(args.device_id)]
    print("[run_test] 运行: " + " ".join(run_cmd))
    rc = subprocess.call(run_cmd, env=env)

    # 清理编译产物，避免在交付目录中残留
    os.remove(out_bin)

    if rc == 0:
        print("[run_test] 验证通过: test pass")
        sys.exit(0)
    fail("验证失败 (退出码 {})，请检查上方输出及 CANN 环境/算子部署情况。".format(rc))


if __name__ == "__main__":
    main()

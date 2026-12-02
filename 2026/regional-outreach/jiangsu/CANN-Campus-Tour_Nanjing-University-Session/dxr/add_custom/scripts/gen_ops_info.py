#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_ops_info.py - 生成 add_custom 算子原型

功能:
    调用 CANN 工具包提供的算子原型生成工具, 基于 op_host 目录下
    opinfo (opapi C++ 接口) 与 tiling 实现, 生成算子原型文件:

        <工程根目录>/op_proto/add_custom_proto.pb

用法:
    python3 gen_ops_info.py <工程根目录> [CANN工具包路径]

    <工程根目录>      必填, add_custom 工程根目录
    [CANN工具包路径]  选填, 缺省时读取环境变量 ASCEND_HOME_PATH
"""

import os
import subprocess
import sys

# 算子名 (需与 opinfo 注册宏 OP_API_REGISTER_SIMPLE 中的算子名一致)
OP_NAME = "add_custom"


def main() -> int:
    # ------------------------------------------------------------------
    # 1. 参数解析
    # ------------------------------------------------------------------
    if len(sys.argv) < 2:
        print(__doc__)
        return 1

    root_path = os.path.abspath(sys.argv[1])
    cann_path = (
        os.path.abspath(sys.argv[2])
        if len(sys.argv) >= 3
        else os.environ.get("ASCEND_HOME_PATH", "")
    )

    if not os.path.isdir(root_path):
        print(f"[ERROR] 工程根目录不存在: {root_path}")
        return 1
    if not cann_path or not os.path.isdir(cann_path):
        print("[ERROR] 未找到 CANN 工具包路径, 请传入第二个参数, "
              "或设置环境变量 ASCEND_HOME_PATH。")
        return 1

    # ------------------------------------------------------------------
    # 2. 定位 CANN 算子原型生成工具 (可通过环境变量 GEN_OPS_INFO_TOOL 覆盖)
    # ------------------------------------------------------------------
    gen_tool = os.environ.get(
        "GEN_OPS_INFO_TOOL",
        os.path.join(cann_path, "tools", "ops_info_gen", "ops_info_gen.py"),
    )
    if not os.path.isfile(gen_tool):
        print(f"[ERROR] 未找到 CANN 算子原型生成工具: {gen_tool}")
        print("        请确认 CANN 工具包安装完整 (8.0 及以上版本), "
              "或设置环境变量 GEN_OPS_INFO_TOOL 指定工具路径后重试。")
        return 1

    # ------------------------------------------------------------------
    # 3. 调用工具生成算子原型
    # ------------------------------------------------------------------
    proto_dir = os.path.join(root_path, "op_proto")
    os.makedirs(proto_dir, exist_ok=True)

    cmd = [
        sys.executable,
        gen_tool,
        "--root", root_path,
        "--cann-path", cann_path,
        "--op-name", OP_NAME,
        "--out", proto_dir,
    ]
    print(f"[INFO] 执行: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[ERROR] 算子原型生成失败 (返回码 {result.returncode})")
        return result.returncode

    proto_file = os.path.join(proto_dir, f"{OP_NAME}_proto.pb")
    if not os.path.isfile(proto_file):
        print(f"[ERROR] 未找到生成的算子原型文件: {proto_file}")
        return 1

    print(f"[INFO] 算子原型生成成功: {proto_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

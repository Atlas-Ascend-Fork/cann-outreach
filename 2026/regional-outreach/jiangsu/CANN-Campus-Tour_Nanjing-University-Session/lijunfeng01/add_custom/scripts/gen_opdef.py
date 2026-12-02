#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_opdef.py —— 辅助脚本：由 op_host/add_custom.json 生成算子 proto 与 tiling 头文件。

本脚本由 CMake 在构建时自动调用，也可单独运行：
    python scripts/gen_opdef.py

CMake 传入的环境变量（均可省略，省略时使用默认值）：
    OP_JSON   : op_def json 路径（默认 <工程根>/op_host/add_custom.json）
    OUT_PROTO : 输出 .proto 路径（默认 <工程根>/build/op_proto/add_custom.proto）
    OUT_INC   : 输出 _inc.h 路径（默认 <工程根>/build/op_proto/add_custom_inc.h）

内部调用 CANN OpDevKit 自带的 gen_opdef.py 完成 json -> proto 转换。
"""
import os
import subprocess
import sys


def find_toolkit_gen_opdef(cann_home):
    """在 CANN 安装目录中查找 OpDevKit 自带的 gen_opdef.py 脚本。"""
    candidates = [
        os.path.join(cann_home, "tools", "op_devkit", "gen_opdef.py"),
        os.path.join(cann_home, "ascend-toolkit", "latest", "tools", "op_devkit", "gen_opdef.py"),
        os.path.join(cann_home, "tools", "gen_opdef.py"),
        os.path.join(cann_home, "tools", "ascend", "op_devkit", "gen_opdef.py"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    op_json = os.environ.get("OP_JSON", os.path.join(root_dir, "op_host", "add_custom.json"))
    out_proto = os.environ.get(
        "OUT_PROTO", os.path.join(root_dir, "build", "op_proto", "add_custom.proto"))
    out_inc = os.environ.get(
        "OUT_INC", os.path.join(root_dir, "build", "op_proto", "add_custom_inc.h"))

    cann_home = os.environ.get("CANN_HOME", "")
    if not cann_home or not os.path.isdir(cann_home):
        print("[ERROR] CANN_HOME 环境变量未设置或目录不存在，请先 source set_env.sh。")
        sys.exit(1)

    toolkit_gen = find_toolkit_gen_opdef(cann_home)
    if toolkit_gen is None:
        print(f"[ERROR] 未找到 CANN 自带的 gen_opdef.py（已在 {cann_home} 下搜索）。")
        print("        请确认 CANN 环境安装完整（包含 OpDevKit 工具）。")
        sys.exit(1)

    os.makedirs(os.path.dirname(out_proto), exist_ok=True)
    cmd = [
        sys.executable, toolkit_gen,
        "--opdef", op_json,
        "--opproto", out_proto,
        "--opproto_inc", out_inc,
    ]
    print("[INFO] 执行: " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("[ERROR] 生成 op_def proto 失败。")
        sys.exit(result.returncode)
    print(f"[OK] 已生成: {out_proto}")
    print(f"[OK] 已生成: {out_inc}")


if __name__ == "__main__":
    main()

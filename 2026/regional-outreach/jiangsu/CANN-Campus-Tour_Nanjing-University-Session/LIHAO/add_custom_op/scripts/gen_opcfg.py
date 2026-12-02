#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_opcfg.py - 生成 opc 编译算子所需的 opcfg.json

opc 需要 opcfg.json 描述待编译算子的来源（opdef 路径、源码目录）与编译选项，
本脚本依据 op_host 下的算子原型 JSON 自动生成该文件。

用法:
    python3 scripts/gen_opcfg.py <算子原型json路径> <opcfg.json输出路径>

示例:
    python3 scripts/gen_opcfg.py op_host/add_custom.json scripts/opcfg.json
"""

import json
import os
import sys


def gen_opcfg(opdef_path, output_path):
    """依据算子原型 json 生成 opcfg.json"""
    with open(opdef_path, "r", encoding="utf-8") as f:
        opdef = json.load(f)

    op_name = opdef["op"]["name"]
    op_name_lower = op_name.lower()
    # 算子工程根目录（op_host 的上一级）
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(opdef_path)))

    compile_flags = {
        "flags_for_npu": ["-std=c++14"],
        "flags_for_ascendc": ["-std=c++14", "--allow-redefinition"],
        "flags_for_x86": ["-std=c++14"],
    }

    opcfg = {
        "compile_flags": compile_flags,
        "customs": {
            op_name_lower: {
                "op_info": {
                    "op": op_name_lower,
                    "path": os.path.abspath(opdef_path),
                    "type": "CUSTOM",
                    "source_dir": [root_dir],
                },
                "source": {
                    "host": [],
                    "kernel": [],
                    "tiling": [],
                },
                "compile_flag": compile_flags,
            }
        },
    }

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(opcfg, f, indent=4, ensure_ascii=False)
    print("opcfg generated: {}".format(os.path.abspath(output_path)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python3 gen_opcfg.py <opdef.json> <opcfg.json>")
        sys.exit(1)
    gen_opcfg(sys.argv[1], sys.argv[2])

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工程完整性与结构检查脚本：检查 gcd123 算子交付目录是否齐备、内容点是否实现。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_ROOT = ["op_host", "op_kernel", "scripts", "build.sh", "CMakeLists.txt", "README.md"]
FORBIDDEN_NAMES = {".git", ".gitignore", ".gitattributes", ".gitmodules", ".gitkeep",
                   "__pycache__", "build", "cache", ".cache", "logs"}

REQUIRED_CONTENT = {
    os.path.join("op_host", "gcd123.cpp"): ["self", "other", "out",
                                            "InferShapeFunc", "TilingFunc",
                                            "DT_FLOAT16", "FORMAT_ND", "IMPL_OP"],
    os.path.join("op_host", "gcd123_tiling.h"): ["Gcd123TilingData", "totalLen"],
    os.path.join("op_kernel", "gcd123.cpp"): ["__aicore__", "gcd123", "KernelGcd",
                                              "GcdInt", "GetValue"],
    os.path.join("build.sh"): ["cmake", "ASCEND_HOME_PATH"],
    os.path.join("CMakeLists.txt"): ["project", "op_host", "op_kernel"],
    os.path.join("README.md"): ["gcd123", "float16", "Broadcast", "build.sh"],
}


def check():
    ok = True

    # 1. 根目录六项
    for name in REQUIRED_ROOT:
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            print("[FAIL] 缺少必需项: %s" % name)
            ok = False
        else:
            print("[ OK ] 存在: %s" % name)

    # 2. 不允许多余的根目录项
    for name in os.listdir(ROOT):
        if name not in REQUIRED_ROOT:
            print("[WARN] 根目录存在未要求的项: %s" % name)

    # 3. 不允许出现 Git 元数据 / 缓存 / 编译产物
    for dirpath, dirnames, filenames in os.walk(ROOT):
        for name in list(dirnames) + filenames:
            if name in FORBIDDEN_NAMES or name.endswith(".log") or name.endswith(".tar.gz"):
                print("[FAIL] 存在禁止项: %s" % os.path.relpath(os.path.join(dirpath, name), ROOT))
                ok = False

    # 4. 关键实现内容点
    for rel, keywords in REQUIRED_CONTENT.items():
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        for kw in keywords:
            if kw in text:
                print("[ OK ] %s 含关键字: %s" % (rel, kw))
            else:
                print("[FAIL] %s 缺少关键字: %s" % (rel, kw))
                ok = False

    # 5. scripts 目录下测试脚本
    scripts_dir = os.path.join(ROOT, "scripts")
    if os.path.isdir(scripts_dir):
        for name in os.listdir(scripts_dir):
            print("[ OK ] scripts/: %s" % name)

    print("=" * 40)
    print("检查结果: %s" % ("通过" if ok else "未通过"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(check())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 工程结构校验脚本

用途：按课程要求检查交付目录是否符合规范
  1. 根目录只包含 op_host/ op_kernel/ scripts/ build.sh CMakeLists.txt README.md 六项
  2. 必要文件齐全
  3. 不包含 .git/ 等 Git 元数据，也不包含编译产物、缓存、日志、压缩包

用法：python3 scripts/verify_project.py [工程根目录]
      不传参数时默认校验本脚本的上上层目录
"""

import os
import sys

ROOT_EXPECTED = {
    "op_host", "op_kernel", "scripts",
    "build.sh", "CMakeLists.txt", "README.md",
}

REQUIRED_FILES = [
    "build.sh",
    "CMakeLists.txt",
    "README.md",
    "op_host/add_custom.cpp",
    "op_host/add_custom_tiling.h",
    "op_kernel/add_custom.cpp",
]

FORBIDDEN_NAMES = {
    ".git", ".gitignore", ".gitattributes", ".gitmodules", ".gitkeep",
    "__pycache__", ".cache", "build", "out", "CMakeFiles",
}

FORBIDDEN_EXT = {".pyc", ".pyo", ".log", ".o", ".so", ".a", ".zip", ".tar", ".gz", ".7z", ".rar"}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(
        os.path.join(os.path.dirname(__file__), os.pardir))
    print("校验目录：%s\n" % root)

    ok = True
    entries = sorted(os.listdir(root))

    # 1. 根目录白名单
    extra = [e for e in entries if e not in ROOT_EXPECTED]
    if extra:
        ok = False
        print("[FAIL] 根目录存在多余项：%s" % ", ".join(extra))
    else:
        print("[ OK ] 根目录仅包含规定的六项")

    missing_root = [e for e in ROOT_EXPECTED if e not in entries]
    if missing_root:
        ok = False
        print("[FAIL] 根目录缺少：%s" % ", ".join(missing_root))

    # 2. 必要文件
    for rel in REQUIRED_FILES:
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            print("[ OK ] %-32s %6d 字节" % (rel, os.path.getsize(p)))
        else:
            ok = False
            print("[FAIL] 缺少文件：%s" % rel)

    # 3. 禁止项扫描
    bad = []
    for cur, dirs, files in os.walk(root):
        for d in list(dirs):
            if d in FORBIDDEN_NAMES:
                bad.append(os.path.join(cur, d))
        for f in files:
            if f in FORBIDDEN_NAMES or os.path.splitext(f)[1].lower() in FORBIDDEN_EXT:
                bad.append(os.path.join(cur, f))
    if bad:
        ok = False
        print("\n[FAIL] 发现禁止的文件/目录：")
        for b in bad:
            print("       %s" % os.path.relpath(b, root))
    else:
        print("[ OK ] 未发现 .git 元数据、构建产物、缓存或压缩包")

    # 4. 文件清单
    print("\n文件清单：")
    total = 0
    for cur, dirs, files in os.walk(root):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(cur, f)
            rel = os.path.relpath(p, root).replace("\\", "/")
            size = os.path.getsize(p)
            total += 1
            print("  %-40s %6d 字节" % (rel, size))

    print("\n共 %d 个文件" % total)
    print("=" * 52)
    print("结论：%s" % ("通过" if ok else "未通过，请按上面的 FAIL 项修正"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

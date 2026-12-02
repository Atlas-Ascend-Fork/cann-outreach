#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提交前自检：严格六项模板 / 禁用文件 / 关键代码。

用法：
    python3 scripts/check_project.py                检查本工程
    python3 scripts/check_project.py /path/to/op    检查任意算子目录
"""
import os
import re
import sys

ROOT_ITEMS = {"op_host", "op_kernel", "scripts", "build.sh", "CMakeLists.txt", "README.md"}
FORBIDDEN = re.compile(
    r"(^|/)(\.git|\.gitignore|\.gitattributes|\.gitmodules|\.gitkeep|test|tests|build|install|"
    r"__pycache__|\.idea|\.vscode)(/|$)|\.(o|so|a|log|zip|tar|gz|7z|rar|pyc|whl)$|~$",
    re.IGNORECASE,
)


def walk(root):
    files, dirs = [], []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root).replace("\\", "/")
        rel = "" if rel == "." else rel
        dirs += [(rel + "/" + d).lstrip("/") for d in dirnames]
        files += [(rel + "/" + f).lstrip("/") for f in filenames]
    return files, dirs


def main():
    root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    print("检查目录：%s" % root)
    if not os.path.isdir(root):
        print("FAIL 目录不存在")
        return 1

    errors, warns = [], []
    entries = set(os.listdir(root))
    missing, extra = ROOT_ITEMS - entries, entries - ROOT_ITEMS
    if missing:
        errors.append("根目录缺少：%s" % ", ".join(sorted(missing)))
    if extra:
        errors.append("根目录多出（必须删除）：%s" % ", ".join(sorted(extra)))
    if not missing and not extra:
        print("PASS 根目录恰好六项：op_host/ op_kernel/ scripts/ build.sh CMakeLists.txt README.md")

    for need in ("op_host", "op_kernel", "scripts"):
        p = os.path.join(root, need)
        if not os.path.isdir(p) or not os.listdir(p):
            errors.append("%s 缺失或为空" % need)

    files, dirs = walk(root)
    for path in files + dirs:
        if FORBIDDEN.search("/" + path):
            errors.append("发现禁用项：%s" % path)
    if not 6 <= len(files) <= 20:
        warns.append("文件数 %d，工程一般 10 个左右" % len(files))

    def read_all(prefix):
        out = []
        for f in files:
            if f.startswith(prefix) and f.rsplit(".", 1)[-1] in ("cpp", "h"):
                with open(os.path.join(root, f), encoding="utf-8", errors="ignore") as fh:
                    out.append(fh.read())
        return "\n".join(out)

    readme = ""
    if os.path.isfile(os.path.join(root, "README.md")):
        with open(os.path.join(root, "README.md"), encoding="utf-8", errors="ignore") as fh:
            readme = fh.read()
    for kw in ("编译", "验证"):
        if kw not in readme:
            errors.append("README.md 缺少「%s」说明" % kw)
    if len(readme) < 400:
        warns.append("README.md 偏短，建议写清功能/环境/编译/验证")

    kernel, host = read_all("op_kernel/"), read_all("op_host/")
    if not re.search(r"\b(Rsqrt|vrsqrt)\b", kernel):
        errors.append("op_kernel 未找到向量化指令 Rsqrt / vrsqrt")
    if "GetTilingData" not in kernel and "GET_TILING_DATA" not in kernel:
        warns.append("op_kernel 未看到 GET_TILING_DATA")
    if "InferShape" not in host:
        errors.append("op_host 未找到 InferShape")
    if "Tiling" not in host:
        errors.append("op_host 未找到 Tiling")

    print("\n逐项文件清单（可直接粘贴到作业说明）：")
    print("%-46s %8s" % ("路径", "字节"))
    print("-" * 56)
    total = 0
    for f in sorted(files):
        size = os.path.getsize(os.path.join(root, f))
        total += size
        print("%-46s %8d" % (f, size))
    print("-" * 56)
    print("%-46s %8d" % ("合计 %d 个文件" % len(files), total))

    print()
    for w in warns:
        print("WARN " + w)
    for e in errors:
        print("FAIL " + e)
    if errors:
        print("\n结论：不通过，请按 FAIL 项修改。")
        return 1
    print("\n结论：通过。根目录六项、无禁用文件、关键代码齐全。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

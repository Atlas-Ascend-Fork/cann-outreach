#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查 add_custom 交付目录是否符合题目的提交约束。

仅使用 Python 标准库，可在任意系统执行：
    python3 scripts/check_delivery.py
"""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
ROOT_ENTRIES = {
    "op_host",
    "op_kernel",
    "scripts",
    "build.sh",
    "CMakeLists.txt",
    "README.md",
}
REQUIRED_FILES = [
    "CMakeLists.txt",
    "build.sh",
    "README.md",
    "op_host/CMakeLists.txt",
    "op_host/add_custom_def.cpp",
    "op_host/add_custom_infershape.cpp",
    "op_host/add_custom_tiling.cpp",
    "op_kernel/CMakeLists.txt",
    "op_kernel/add_custom.cpp",
    "op_kernel/add_custom.h",
    "op_kernel/add_custom_tiling_data.h",
    "op_kernel/add_custom_tiling_key.h",
    "scripts/gen_data.py",
    "scripts/verify_result.py",
]
FORBIDDEN_DIR_NAMES = {
    ".git",
    "__pycache__",
    "build",
    "build_out",
    "data",
    ".cache",
    ".idea",
    ".vscode",
}
FORBIDDEN_FILE_NAMES = {
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    ".gitkeep",
    ".DS_Store",
}
FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".o",
    ".so",
    ".a",
    ".run",
    ".log",
    ".zip",
    ".tar",
    ".gz",
    ".7z",
}


def main() -> int:
    problems = []
    if not ROOT.is_dir():
        print(f"FAIL: 工程目录不存在: {ROOT}")
        return 1

    actual_entries = {p.name for p in ROOT.iterdir()}
    missing_entries = ROOT_ENTRIES - actual_entries
    extra_entries = actual_entries - ROOT_ENTRIES
    if missing_entries:
        problems.append(f"缺少根目录条目: {sorted(missing_entries)}")
    if extra_entries:
        problems.append(f"根目录存在多余条目: {sorted(extra_entries)}")

    for rel_path in REQUIRED_FILES:
        if not (ROOT / rel_path).is_file():
            problems.append(f"缺少文件: {rel_path}")

    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if path.is_dir() and path.name in FORBIDDEN_DIR_NAMES:
            problems.append(f"存在禁止的目录: {rel}")
        if path.is_file():
            if path.name in FORBIDDEN_FILE_NAMES:
                problems.append(f"存在禁止的 Git/系统元数据: {rel}")
            if path.suffix.lower() in FORBIDDEN_SUFFIXES:
                problems.append(f"存在禁止的产物/压缩文件: {rel}")

    for required_dir in ("op_host", "op_kernel", "scripts"):
        if not (ROOT / required_dir).is_dir():
            problems.append(f"不是目录: {required_dir}")

    if problems:
        print("FAIL: 交付目录检查未通过")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("PASS: 交付目录结构符合要求")
    print(f"root entries ({len(ROOT_ENTRIES)}): {sorted(ROOT_ENTRIES)}")
    print(f"files: {len([p for p in ROOT.rglob('*') if p.is_file()])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

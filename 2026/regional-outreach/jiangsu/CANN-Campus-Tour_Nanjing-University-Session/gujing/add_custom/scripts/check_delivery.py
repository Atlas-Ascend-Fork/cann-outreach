#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 工程交付自检脚本。

校验内容：
    1. 工程根目录"有且仅有"六项：op_host/、op_kernel/、scripts/、build.sh、CMakeLists.txt、README.md；
    2. 不得出现 .git/、.gitignore、.gitattributes、.gitmodules、.gitkeep 等 Git 元数据；
    3. 不得出现编译产物、缓存、日志、压缩包等无关文件（__pycache__、build/、*.o、*.log、*.tar.gz …）；
    4. 必备源文件存在，且 op_host/ 与 op_kernel/ 的 tiling 结构体定义保持一致；
    5. README.md 覆盖"算子功能 / 适用环境 / 编译命令 / 验证方法"四项说明。

用法：
    python3 scripts/check_delivery.py [--root <工程根目录>] [--strict]

退出码：0 通过；1 存在问题；2 参数错误。
"""

import argparse
import os
import re
import sys

EXPECTED_ROOT_ITEMS = {"op_host", "op_kernel", "scripts", "build.sh", "CMakeLists.txt", "README.md"}

REQUIRED_FILES = [
    "op_host/add_custom_tiling.h",
    "op_host/add_custom_tiling.cpp",
    "op_host/main.cpp",
    "op_kernel/add_custom.cpp",
    "scripts/gen_data.py",
    "scripts/verify_result.py",
    "scripts/simulate_kernel.py",
    "scripts/check_delivery.py",
    "build.sh",
    "CMakeLists.txt",
    "README.md",
]

FORBIDDEN_DIR_NAMES = {".git", "__pycache__", "build", "out", ".idea", ".vscode", ".cache"}
FORBIDDEN_FILE_PATTERNS = [
    r"^\.gitignore$",
    r"^\.gitattributes$",
    r"^\.gitmodules$",
    r"^\.gitkeep$",
    r"\.o$",
    r"\.so$",
    r"\.a$",
    r"\.log$",
    r"\.tar$",
    r"\.tar\.gz$",
    r"\.zip$",
    r"\.bin$",
    r"\.pyc$",
    r"~$",
    r"^\.DS_Store$",
]

README_KEYWORDS = {
    "算子功能": ["算子功能", "功能说明"],
    "适用环境": ["适用环境", "环境要求"],
    "编译命令": ["编译", "build.sh"],
    "验证方法": ["验证", "verify_result"],
}


def fail(msg: str):
    print("[FAIL] {}".format(msg))


def ok(msg: str):
    print("[ OK ] {}".format(msg))


def check_root(root: str):
    items = sorted(os.listdir(root))
    unexpected = [i for i in items if i not in EXPECTED_ROOT_ITEMS]
    missing = sorted(EXPECTED_ROOT_ITEMS - set(items))

    if missing:
        fail("根目录缺少：{}".format(", ".join(missing)))
    else:
        ok("根目录六项齐全：{}".format(", ".join(sorted(EXPECTED_ROOT_ITEMS))))

    if unexpected:
        fail("根目录存在多余项：{}".format(", ".join(unexpected)))
    else:
        ok("根目录无多余项")

    return not missing and not unexpected


def check_forbidden(root: str):
    problems = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in list(dirnames):
            if name in FORBIDDEN_DIR_NAMES:
                problems.append(os.path.relpath(os.path.join(dirpath, name), root) + "/")
        for name in filenames:
            for pattern in FORBIDDEN_FILE_PATTERNS:
                if re.search(pattern, name):
                    problems.append(os.path.relpath(os.path.join(dirpath, name), root))
                    break

    if problems:
        for p in sorted(set(problems)):
            fail("禁止出现的文件/目录：{}".format(p))
        return False
    ok("未发现 Git 元数据、编译产物、缓存与压缩包")
    return True


def check_required_files(root: str):
    all_exist = True
    for rel in REQUIRED_FILES:
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            continue
        all_exist = False
        fail("缺少必备文件：{}".format(rel))
    if all_exist:
        ok("必备文件齐全（{} 个）".format(len(REQUIRED_FILES)))
    return all_exist


def check_tiling_consistency(root: str):
    header = os.path.join(root, "op_host/add_custom_tiling.h")
    kernel = os.path.join(root, "op_kernel/add_custom.cpp")
    if not (os.path.isfile(header) and os.path.isfile(kernel)):
        return False

    with open(header, encoding="utf-8") as fp:
        header_text = fp.read()
    with open(kernel, encoding="utf-8") as fp:
        kernel_text = fp.read()

    if "struct AddCustomTilingData" not in header_text:
        fail("op_host/add_custom_tiling.h 未定义 AddCustomTilingData")
        return False
    if "add_custom_tiling.h" not in kernel_text:
        fail("op_kernel/add_custom.cpp 未包含 add_custom_tiling.h")
        return False
    if "add_custom" not in kernel_text or "__global__" not in kernel_text:
        fail("op_kernel/add_custom.cpp 未找到 __global__ 核函数")
        return False

    ok("Host / Kernel 共用同一 Tiling 结构体，核函数入口存在")
    return True


def check_readme(root: str, strict: bool):
    path = os.path.join(root, "README.md")
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8") as fp:
        text = fp.read()

    missing = []
    for section, keywords in README_KEYWORDS.items():
        if not any(k in text for k in keywords):
            missing.append(section)

    if missing:
        msg = "README.md 缺少说明：{}".format(", ".join(missing))
        if strict:
            fail(msg)
            return False
        print("[WARN] {}".format(msg))
        return True

    ok("README.md 覆盖算子功能 / 适用环境 / 编译命令 / 验证方法")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="check add_custom delivery structure")
    default_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--root", type=str, default=default_root, help="工程根目录")
    parser.add_argument("--strict", action="store_true", help="把 WARN 也视为失败")
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print("[ERROR] 目录不存在：{}".format(root), file=sys.stderr)
        return 2

    print("=" * 68)
    print("add_custom 交付自检：{}".format(root))
    print("=" * 68)

    results = [
        check_root(root),
        check_forbidden(root),
        check_required_files(root),
        check_tiling_consistency(root),
        check_readme(root, args.strict),
    ]

    print("-" * 68)
    if all(results):
        print("[RESULT] 自检通过")
        return 0
    print("[RESULT] 自检未通过，请按上面的提示修正")
    return 1


if __name__ == "__main__":
    sys.exit(main())

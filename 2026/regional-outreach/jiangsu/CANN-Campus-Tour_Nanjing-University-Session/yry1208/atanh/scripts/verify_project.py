#!/usr/bin/env python3
"""Static delivery/packaging checks for the add_custom operator project.

This script does not require CANN, a compiler or an Ascend device. It checks:
  * the six required top-level entries and no extras,
  * the required source files,
  * absence of Git metadata, build products, caches, logs and archives,
  * key operator declarations in the Host and Kernel sources.

Run this before handing over or packaging the directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_TOP_LEVEL = {
    "op_host",
    "op_kernel",
    "scripts",
    "build.sh",
    "CMakeLists.txt",
    "README.md",
}

REQUIRED_FILES = {
    "CMakeLists.txt",
    "build.sh",
    "README.md",
    "op_host/add_custom.cpp",
    "op_host/add_custom_tiling.h",
    "op_kernel/add_custom.cpp",
    "op_kernel/add_custom_tiling.h",
    "scripts/gen_test_data.py",
    "scripts/check_result.py",
    "scripts/run_st_test.sh",
    "scripts/verify_project.py",
}

FORBIDDEN_DIRS = {
    ".git",
    ".svn",
    ".hg",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    "__pycache__",
    "build",
    "build_out",
    "dist",
    "node_modules",
}

FORBIDDEN_NAMES = {
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    ".gitkeep",
    ".ds_store",
    "thumbs.db",
    "desktop.ini",
}

FORBIDDEN_SUFFIXES = {
    ".o",
    ".obj",
    ".so",
    ".a",
    ".dll",
    ".exe",
    ".pyc",
    ".pyo",
    ".log",
    ".tmp",
    ".swp",
    ".zip",
    ".tar",
    ".tgz",
    ".gz",
    ".7z",
    ".rar",
    ".run",
    ".bin",
    ".npy",
    ".npz",
    ".om",
    ".onnx",
}

errors: list[str] = []


def error(message: str) -> None:
    errors.append(message)


def check_top_level() -> None:
    if not PROJECT_ROOT.is_dir():
        error(f"project root is not a directory: {PROJECT_ROOT}")
        return

    actual = {entry.name for entry in PROJECT_ROOT.iterdir()}
    missing = REQUIRED_TOP_LEVEL - actual
    extra = actual - REQUIRED_TOP_LEVEL
    if missing:
        error("missing top-level entries: " + ", ".join(sorted(missing)))
    if extra:
        error("unexpected top-level entries: " + ", ".join(sorted(extra)))


def check_required_files() -> None:
    for relative in sorted(REQUIRED_FILES):
        path = PROJECT_ROOT / relative
        if not path.is_file():
            error(f"missing required file: {relative}")


def check_forbidden_artifacts() -> None:
    for path in sorted(PROJECT_ROOT.rglob("*")):
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        name_lower = path.name.lower()

        if path.is_symlink():
            error(f"symbolic link is not part of the deliverable: {relative}")
            continue

        if path.is_dir() and name_lower in FORBIDDEN_DIRS:
            error(f"forbidden directory: {relative}")
            continue

        if name_lower in FORBIDDEN_NAMES or name_lower.startswith(".git"):
            error(f"forbidden Git/metadata file: {relative}")
        if path.is_file() and path.suffix.lower() in FORBIDDEN_SUFFIXES:
            error(f"forbidden generated/binary file: {relative}")


def read_text(relative: str) -> str:
    path = PROJECT_ROOT / relative
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        error(f"file is not UTF-8 text: {relative}")
        return ""


def require_tokens(relative: str, tokens: list[str]) -> None:
    text = read_text(relative)
    for token in tokens:
        if token not in text:
            error(f"{relative} does not contain expected token: {token!r}")


def check_source_contract() -> None:
    require_tokens(
        "op_host/add_custom.cpp",
        [
            'this->Input("x")',
            'this->Input("y")',
            'this->Output("z")',
            "ge::DT_FLOAT16",
            "ge::FORMAT_ND",
            "SetInferShape",
            "TilingFunc",
            "OP_ADD(AddCustom)",
        ],
    )
    require_tokens(
        "op_kernel/add_custom.cpp",
        [
            "void add_custom(",
            "AscendC::Add(",
            "AscendC::DataCopyPad(",
            "REGISTER_TILING_DEFAULT(AddCustomTilingData)",
        ],
    )
    require_tokens(
        "CMakeLists.txt",
        [
            "find_package(ASC REQUIRED)",
            "npu_op_code_gen(",
            "npu_op_kernel_sources(",
            "npu_op_package_add(",
        ],
    )
    require_tokens(
        "build.sh",
        [
            "cmake --build",
            "--target binary package",
        ],
    )
    require_tokens(
        "README.md",
        [
            "bash build.sh",
            "scripts/run_st_test.sh",
            "scripts/gen_test_data.py",
            "scripts/check_result.py",
        ],
    )


def main() -> int:
    check_top_level()
    check_required_files()
    check_forbidden_artifacts()
    check_source_contract()

    files = sorted(
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in PROJECT_ROOT.rglob("*")
        if path.is_file()
    )

    if errors:
        print("add_custom project verification FAILED:", file=sys.stderr)
        for item in errors:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print("add_custom project verification PASSED")
    print(f"  project root : {PROJECT_ROOT}")
    print(f"  root entries : {', '.join(sorted(REQUIRED_TOP_LEVEL))}")
    print(f"  file count   : {len(files)}")
    for relative in files:
        print(f"    {relative}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

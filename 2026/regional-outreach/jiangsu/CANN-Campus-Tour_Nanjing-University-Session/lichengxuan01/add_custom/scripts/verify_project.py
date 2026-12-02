#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


EXPECTED_ROOT = {
    "op_host",
    "op_kernel",
    "scripts",
    "build.sh",
    "CMakeLists.txt",
    "README.md",
}

FORBIDDEN_NAMES = {
    ".git",
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    ".gitkeep",
    "__pycache__",
    "build",
}


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "project",
        nargs="?",
        default=".",
        help="Path to the add_custom project directory.",
    )
    args = parser.parse_args()
    root = Path(args.project).resolve()
    if not root.is_dir():
        fail(f"project directory not found: {root}")

    actual_root = {path.name for path in root.iterdir()}
    if actual_root != EXPECTED_ROOT:
        missing = sorted(EXPECTED_ROOT - actual_root)
        extra = sorted(actual_root - EXPECTED_ROOT)
        fail(f"root items differ; missing={missing}, extra={extra}")

    forbidden = [
        path.relative_to(root)
        for path in root.rglob("*")
        if path.name in FORBIDDEN_NAMES
    ]
    if forbidden:
        fail(f"forbidden paths found: {forbidden}")

    required_files = [
        "op_host/CMakeLists.txt",
        "op_host/add_custom.cpp",
        "op_kernel/CMakeLists.txt",
        "op_kernel/add_custom.cpp",
        "op_kernel/add_custom_tiling.h",
    ]
    for relative in required_files:
        if not (root / relative).is_file():
            fail(f"required file missing: {relative}")

    host = (root / "op_host/add_custom.cpp").read_text(encoding="utf-8")
    kernel = (root / "op_kernel/add_custom.cpp").read_text(encoding="utf-8")
    checks = {
        "operator registration": "OP_ADD(AddCustom)" in host,
        "float16 input prototype": "ge::DT_FLOAT16" in host,
        "ND format": "ge::FORMAT_ND" in host,
        "AIV kernel entry": 'extern "C" __global__ __aicore__ void add_custom'
        in kernel,
        "vector add instruction": "Add(zLocal, xLocal, yLocal, currentLength)"
        in kernel,
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    if failed_checks:
        fail(f"source checks failed: {failed_checks}")

    print(f"PASS: {root}")
    for name in checks:
        print(f"  - {name}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline structure and source checks for the add_custom project.

The check does not need CANN, an Ascend device, or any third-party Python
package. It verifies the fixed top-level layout, required source markers, and
the absence of Git metadata, caches, build products, logs and archives.

By default a generated build/ or build_out/ directory is tolerated (and noted)
so the check remains useful after a local build. Use --strict when preparing
the directory for delivery.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ALLOWED_ROOT = {
    "op_host",
    "op_kernel",
    "scripts",
    "build.sh",
    "CMakeLists.txt",
    "README.md",
}
GENERATED_ROOT = {"build", "build_out"}

REQUIRED = {
    "op_host": "dir",
    "op_kernel": "dir",
    "scripts": "dir",
    "build.sh": "file",
    "CMakeLists.txt": "file",
    "README.md": "file",
    "op_host/add_custom.cpp": "file",
    "op_host/add_custom_tiling.h": "file",
    "op_kernel/add_custom.cpp": "file",
    "scripts/test_add_custom.py": "file",
    "scripts/verify_project.py": "file",
}

FORBIDDEN_NAMES = {
    ".git",
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    ".gitkeep",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".cache",
    ".DS_Store",
    "Thumbs.db",
}

ARTIFACT_SUFFIXES = {
    ".o",
    ".obj",
    ".so",
    ".dll",
    ".a",
    ".lib",
    ".pyc",
    ".pyo",
    ".run",
    ".whl",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".7z",
    ".rar",
    ".log",
    ".npy",
    ".bin",
    ".om",
    ".onnx",
}

SOURCE_MARKERS = {
    "op_host/add_custom.cpp": [
        "OP_ADD(AddCustom)",
        "TilingFunc",
        "TilingPrepare",
        "DT_FLOAT16",
        "FORMAT_ND",
        "GetOriginShape",
        "SetInferShape",
    ],
    "op_host/add_custom_tiling.h": [
        "AddCustomTilingData",
        "TILING_DATA_FIELD_DEF",
        "REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)",
    ],
    "op_kernel/add_custom.cpp": [
        "extern \"C\" __global__ __aicore__ void add_custom",
        "GET_TILING_DATA",
        "DataCopyPad",
        "AscendC::Add",
        "GetBlockIdx",
    ],
    "build.sh": [
        "cmake -S",
        "cmake --build",
        "SOC_VERSION",
    ],
    "CMakeLists.txt": [
        "ascendc.cmake",
        "ascendc_library",
        "add_custom_host",
        "add_custom_kernel",
    ],
    "README.md": [
        "## 算子功能",
        "## 适用环境",
        "## 编译",
        "## 验证",
        "z = x + y",
        "float16",
        "ND",
    ],
}


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_root(errors: list[str], strict: bool, warnings: list[str]) -> None:
    entries = {path.name for path in ROOT.iterdir()}
    missing = sorted(ALLOWED_ROOT - entries)
    if missing:
        fail(errors, f"missing top-level item(s): {', '.join(missing)}")

    extra = entries - ALLOWED_ROOT
    if strict:
        for name in sorted(extra):
            fail(errors, f"unexpected top-level item in delivery: {name}")
    else:
        for name in sorted(extra & GENERATED_ROOT):
            warnings.append(f"generated directory is present (not for delivery): {name}")
        for name in sorted(extra - GENERATED_ROOT):
            fail(errors, f"unexpected top-level item: {name}")


def check_required_types(errors: list[str]) -> None:
    for rel_path, kind in REQUIRED.items():
        path = ROOT / rel_path
        if kind == "dir" and not path.is_dir():
            fail(errors, f"required directory is missing: {rel_path}/")
        elif kind == "file" and not path.is_file():
            fail(errors, f"required file is missing: {rel_path}")


def check_tree(errors: list[str]) -> int:
    file_count = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if not rel.parts:
            continue
        # Generated build trees are rejected at the root in --strict mode and
        # ignored otherwise; scanning them would only add noise.
        if rel.parts[0] in GENERATED_ROOT:
            continue

        if path.is_symlink():
            fail(errors, f"symbolic link is not allowed: {rel.as_posix()}")
            continue

        for part in rel.parts:
            if part in FORBIDDEN_NAMES:
                fail(errors, f"forbidden Git/cache entry: {rel.as_posix()}")
                break

        if path.is_dir():
            continue

        file_count += 1
        suffix = path.suffix.lower()
        if suffix in ARTIFACT_SUFFIXES:
            fail(errors, f"build/log/archive artifact is not allowed: {rel.as_posix()}")

        if path.name == "build.sh" or suffix == ".sh":
            if b"\r\n" in path.read_bytes():
                fail(errors, f"shell script must use LF line endings: {rel.as_posix()}")
    return file_count


def check_sources(errors: list[str]) -> None:
    for rel_path, markers in SOURCE_MARKERS.items():
        path = ROOT / rel_path
        if not path.is_file():
            continue
        try:
            text = read_text(path)
        except UnicodeDecodeError:
            fail(errors, f"file is not valid UTF-8: {rel_path}")
            continue
        for marker in markers:
            if marker not in text:
                fail(errors, f"missing marker {marker!r} in {rel_path}")

    scripts_dir = ROOT / "scripts"
    if scripts_dir.is_dir():
        for path in sorted(scripts_dir.rglob("*.py")):
            try:
                ast.parse(read_text(path), filename=str(path))
            except (SyntaxError, UnicodeDecodeError) as exc:
                fail(errors, f"invalid Python in {path.relative_to(ROOT).as_posix()}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require exactly the six top-level items and no generated directories",
    )
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    check_root(errors, args.strict, warnings)
    check_required_types(errors)
    file_count = check_tree(errors)
    check_sources(errors)

    for warning in warnings:
        print(f"warning: {warning}")

    if errors:
        print("FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(f"PASS: add_custom project structure and source checks passed "
          f"({file_count} files, strict={args.strict}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

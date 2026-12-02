#!/usr/bin/env python3
"""Structural audit of the delivered gcd123 project.

The audit is intentionally strict: the project root must contain exactly the
six requested entries, the source tree must not contain Git metadata, build
products, caches, logs or archives, and the essential operator declarations
must be present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]

ALLOWED_ROOT_ENTRIES = {
    "op_host",
    "op_kernel",
    "scripts",
    "build.sh",
    "CMakeLists.txt",
    "README.md",
}

REQUIRED_FILES = [
    "build.sh",
    "CMakeLists.txt",
    "README.md",
    "op_host/gcd123.cpp",
    "op_kernel/gcd123.cpp",
    "op_kernel/gcd123_tiling.h",
    "scripts/build_operator.sh",
    "scripts/check_project.py",
    "scripts/gcd123.json",
    "scripts/gcd123_reference.py",
    "scripts/gen_testdata.py",
    "scripts/run_validation.sh",
    "scripts/selftest_reference.py",
    "scripts/verify_result.py",
]

ALLOWED_FILES = set(REQUIRED_FILES)
ALLOWED_DIRS = {"op_host", "op_kernel", "scripts"}

FORBIDDEN_NAMES = {
    ".git",
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    ".gitkeep",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "build",
    "build_out",
    "CMakeFiles",
    "CMakeCache.txt",
    "node_modules",
    "test",
    "tests",
    "log",
    "logs",
}

FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".o",
    ".obj",
    ".so",
    ".a",
    ".lib",
    ".dll",
    ".exe",
    ".run",
    ".log",
    ".tmp",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".7z",
    ".rar",
    ".npy",
    ".npz",
    ".bin",
    ".whl",
}

TEXT_SUFFIXES = {
    "",
    ".md",
    ".txt",
    ".json",
    ".cpp",
    ".h",
    ".hpp",
    ".sh",
    ".py",
    ".cmake",
}


def fail(errors: List[str], message: str) -> None:
    errors.append(message)


def check_root_layout(errors: List[str]) -> None:
    entries = {entry.name for entry in ROOT.iterdir()}
    missing = ALLOWED_ROOT_ENTRIES - entries
    extra = entries - ALLOWED_ROOT_ENTRIES
    if missing:
        fail(errors, f"missing required root entries: {sorted(missing)}")
    if extra:
        fail(errors, f"unexpected root entries (only six are allowed): {sorted(extra)}")


def check_required_files(errors: List[str]) -> None:
    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            fail(errors, f"missing required file: {relative}")
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT).as_posix()
        if path.is_file() and relative not in ALLOWED_FILES:
            fail(errors, f"unexpected file in the delivered project: {relative}")
        if path.is_dir() and relative not in ALLOWED_DIRS:
            fail(errors, f"unexpected directory in the delivered project: {relative}")


def check_forbidden_paths(errors: List[str]) -> None:
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        for part in relative.parts:
            if part.lower() in FORBIDDEN_NAMES or part in FORBIDDEN_NAMES:
                fail(errors, f"forbidden path component: {relative.as_posix()}")
                break
        if path.is_file() and path.suffix.lower() in FORBIDDEN_SUFFIXES:
            fail(errors, f"forbidden file type: {relative.as_posix()}")


def check_text_files(errors: List[str]) -> Dict[str, str]:
    contents: Dict[str, str] = {}
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name.lower() != "cmakelists.txt":
            continue
        data = path.read_bytes()
        if b"\x00" in data:
            fail(errors, f"contains NUL bytes: {path.relative_to(ROOT).as_posix()}")
            continue
        if b"\r\n" in data:
            fail(errors, f"contains CRLF line endings: {path.relative_to(ROOT).as_posix()}")
        try:
            contents[path.relative_to(ROOT).as_posix()] = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            fail(errors, f"not valid UTF-8: {path.relative_to(ROOT).as_posix()} ({exc})")
    return contents


def check_text_contract(contents: Dict[str, str], errors: List[str]) -> None:
    expected_fragments = {
        "op_host/gcd123.cpp": [
            'this->Input("self")',
            'this->Input("other")',
            'this->Output("out")',
            "ge::InferShape",
            "ge::InferDataType",
            "optiling::TilingFunc",
            "OP_ADD(Gcd123)",
        ],
        "op_kernel/gcd123.cpp": [
            "void gcd123(",
            "REGISTER_TILING_DEFAULT(Gcd123TilingData)",
            "GcdU32",
        ],
        "README.md": ["算子功能", "适用环境", "编译", "验证"],
        "scripts/gcd123.json": ['"op": "Gcd123"', '"name": "self"', '"name": "other"', '"name": "out"'],
    }
    for relative, fragments in expected_fragments.items():
        text = contents.get(relative, "")
        for fragment in fragments:
            if fragment not in text:
                fail(errors, f"{relative} is missing expected fragment: {fragment!r}")
    if "git init" in contents.get("README.md", ""):
        fail(errors, "README.md must not ask the user to run git init")


def check_json(errors: List[str]) -> None:
    path = ROOT / "scripts" / "gcd123.json"
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(errors, f"invalid JSON in scripts/gcd123.json: {exc}")
        return
    if not isinstance(data, list) or len(data) != 1:
        fail(errors, "scripts/gcd123.json must contain a one-element list")
        return
    op = data[0]
    if op.get("op") != "Gcd123":
        fail(errors, "operator type in gcd123.json must be Gcd123")
    if [item.get("name") for item in op.get("input_desc", [])] != ["self", "other"]:
        fail(errors, "gcd123.json inputs must be self and other")
    if [item.get("name") for item in op.get("output_desc", [])] != ["out"]:
        fail(errors, "gcd123.json output must be out")


def check_scripts_compile(errors: List[str]) -> None:
    import ast

    for path in sorted((ROOT / "scripts").glob("*.py")):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            fail(errors, f"Python syntax error in {path.relative_to(ROOT).as_posix()}: {exc}")


def main() -> int:
    errors: List[str] = []
    check_root_layout(errors)
    check_required_files(errors)
    check_forbidden_paths(errors)
    contents = check_text_files(errors)
    check_text_contract(contents, errors)
    check_json(errors)
    check_scripts_compile(errors)

    if errors:
        print("FAIL: project audit found problems:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    files = sorted(path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*") if path.is_file())
    print(f"PASS: gcd123 project audit ({len(files)} files; exactly six root entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

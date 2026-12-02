#!/usr/bin/env python3
"""Check the required source-only Atanh project layout without building it."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"op_host", "op_kernel", "scripts", "build.sh", "CMakeLists.txt", "README.md"}
FORBIDDEN_NAMES = {".git", ".gitignore", ".gitattributes", ".gitmodules", ".gitkeep", "test", "tests", "build"}

actual = {p.name for p in ROOT.iterdir()}
errors = []
if actual != EXPECTED:
    errors.append(f"root entries differ: missing={sorted(EXPECTED-actual)}, extra={sorted(actual-EXPECTED)}")
for path in ROOT.rglob("*"):
    if path.name in FORBIDDEN_NAMES:
        errors.append(f"forbidden path: {path.relative_to(ROOT)}")
if errors:
    print("Structure check failed:")
    print("\n".join(f"- {e}" for e in errors))
    sys.exit(1)
print("Required six-entry root layout is present; no forbidden directory or Git metadata found.")

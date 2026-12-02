#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# add_custom operator - auxiliary build script.
#
# This is an ALTERNATIVE build path to ./build.sh (CMake). It delegates to the
# CANN op-build tool using scripts/config.yaml.
#
# Prerequisites:
#   source $ASCEND_HOME_HOME/set_env.bash
#
# Usage (from the project root):
#   python3 scripts/op_build.py --build --soc_version=Ascend310P3
#   python3 scripts/op_build.py --clean
# ---------------------------------------------------------------------------
import argparse
import os
import subprocess
import sys


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _find_cann_home():
    return os.environ.get("CANN_CTK_HOME") or os.environ.get("ASCEND_HOME")


def main():
    parser = argparse.ArgumentParser(description="add_custom auxiliary build")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true", help="build the operator")
    group.add_argument("--clean", action="store_true", help="clean build outputs")
    parser.add_argument("--soc_version", type=str, default="", help="target SoC version")
    args = parser.parse_args()

    root = _project_root()
    config_path = os.path.join(root, "scripts", "config.yaml")

    cann_home = _find_cann_home()
    if not cann_home:
        print("ERROR: CANN_CTK_HOME / ASCEND_HOME is not set.")
        print("Source the CANN environment first: source $ASCEND_HOME_HOME/set_env.bash")
        sys.exit(1)

    # Locate the CANN-provided op-build tool.
    op_build_tool = os.path.join(cann_home, "tools", "op_build", "op_build.py")
    if not os.path.exists(op_build_tool):
        print(f"WARNING: CANN op-build tool not found at:\n  {op_build_tool}")
        print("Use the CMake build instead: ./build.sh")
        sys.exit(2)

    cmd = [sys.executable, op_build_tool, "--config", config_path]
    if args.clean:
        cmd.append("--clean")
    else:
        cmd.append("--build")
    if args.soc_version:
        cmd += ["--soc_version", args.soc_version]

    print("Running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd, cwd=root))


if __name__ == "__main__":
    main()

#!/bin/bash
# 清理 add_custom 算子工程编译产物
script_path=$(cd "$(dirname "$0")/.." && pwd)
rm -rf "$script_path/build_out"
rm -rf "$script_path/test/build"
rm -rf "$script_path/test/output"
echo "[INFO] 已清理 build_out/ 与 test/ 下的编译产物"

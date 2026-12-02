#!/bin/bash
# add_custom 一键构建 + 测试脚本
set -e
script_dir=$(cd "$(dirname "$0")" && pwd)
root_dir=$(dirname "$script_dir")

echo "== [1/2] 编译算子工程"
bash "$root_dir/build.sh" "$@"

echo "== [2/2] 运行 Python 单元测试"
python3 "$script_dir/test_add_custom.py"

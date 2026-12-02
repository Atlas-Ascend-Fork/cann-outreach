#!/bin/bash
# ==============================================================================
# check_project.sh — 检查 add_custom 工程文件完整性
#
# 用法：
#   bash scripts/check_project.sh
# ==============================================================================
set -e

cur_dir=$(cd "$(dirname "$0")/.." && pwd)
echo "[check] project root: ${cur_dir}"

required_files=(
    "CMakeLists.txt"
    "build.sh"
    "README.md"
    "op_host/add_custom.cpp"
    "op_kernel/add_custom.cpp"
    "scripts/gen_data.py"
    "scripts/verify_result.py"
)

failed=0
for f in "${required_files[@]}"; do
    if [ -f "${cur_dir}/${f}" ]; then
        echo "[check] OK      ${f}"
    else
        echo "[check] MISSING ${f}"
        failed=1
    fi
done

# 检查是否混入 git 元数据 / 编译产物
for bad in ".git" ".gitignore" ".gitattributes" "build" "output"; do
    if [ -e "${cur_dir}/${bad}" ]; then
        echo "[check] WARNING: found '${bad}' — 交付前请移除"
    fi
done

if [ ${failed} -eq 0 ]; then
    echo "[check] Project files are complete."
else
    echo "[check] Project files incomplete!"
    exit 1
fi

#!/bin/bash
# 工程结构与交付内容自检脚本（只读，不编译）。
# 用法: bash scripts/check_project.sh
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

fail() { echo "[FAIL] $*" >&2; exit 1; }

# 1. 工程根目录必须且只包含六项
for item in op_host op_kernel scripts build.sh CMakeLists.txt README.md; do
    [[ -e "$item" ]] || fail "缺少工程根目录项: $item"
done
for item in * .*; do
    case "$item" in
        .|..|op_host|op_kernel|scripts|build.sh|CMakeLists.txt|README.md) ;;
        *) fail "工程根目录出现多余项: $item" ;;
    esac
done

# 2. 关键文件检查
for f in op_host/gcd123.cpp op_host/CMakeLists.txt \
         op_kernel/gcd123.cpp op_kernel/gcd123_tiling.h op_kernel/CMakeLists.txt \
         build.sh CMakeLists.txt README.md; do
    [[ -s "$f" ]] || fail "文件缺失或为空: $f"
done

# 3. 交付目录不得包含 Git 元数据/缓存/编译产物/日志/压缩包
bad="$(find . \( -name '.git*' -o -name '*.o' -o -name '*.so' -o -name 'build' \
    -o -name '*.log' -o -name '*.zip' -o -name '*.tar*' -o -name '__pycache__' \) -print)"
[[ -z "$bad" ]] || fail "发现不应交付的文件: $bad"

echo "[OK] 工程结构与交付内容检查通过: ${PROJECT_ROOT}"

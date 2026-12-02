#!/usr/bin/env bash
# InplaceRsqrt 算子构建入口
#   bash build.sh          编译，产物 build/libinplace_rsqrt.so
#   bash build.sh clean    只清理 build/ install/
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${PROJECT_DIR}"

if [[ "${1:-}" == "clean" ]]; then
    rm -rf build install
    find . -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
    echo "[build.sh] 已清理 build/ install/ __pycache__/"
    exit 0
fi

export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
if [[ -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi
if [[ ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "[build.sh] 错误：ASCEND_HOME_PATH=${ASCEND_HOME_PATH} 不存在" >&2
    exit 1
fi

rm -rf build
cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}"
cmake --build build -j"$(nproc 2>/dev/null || echo 4)"

echo "[build.sh] 构建完成：build/libinplace_rsqrt.so"
echo "[build.sh] 提交前请执行 bash build.sh clean"

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH="${1:-${PROJECT_DIR}/output/add_custom.om}"
SHAPES="${SHAPES:-8,16 32,64 128,512}"

if [ ! -f "${MODEL_PATH}" ]; then
    echo "ERROR: model not found: ${MODEL_PATH}" >&2
    echo "请先执行 bash build.sh 完成编译。" >&2
    exit 1
fi

for shape in ${SHAPES}; do
    echo "==== verify shape: ${shape} ===="
    python3 "${SCRIPT_DIR}/verify_add_custom.py" --model "${MODEL_PATH}" --shape "${shape}"
done

echo "All shapes verified."
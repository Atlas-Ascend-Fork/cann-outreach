#!/bin/bash
# Gcd123 算子构建入口脚本
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 使用说明
usage() {
    echo "Usage: bash build.sh [-v <Ascend CANN version>] [-t <target>]"
    echo "  -v : CANN 版本号，默认 8.0.RC1"
    echo "  -t : 构建目标，可选 asburnout（自定义算子包），默认 asburnout"
    echo "示例: bash build.sh -v 8.0.RC1"
}

VERSION=8.0.RC1
TARGET=asburnout
while getopts "v:t:h" opt; do
    case "$opt" in
        v) VERSION="$OPTARG" ;;
        t) TARGET="$OPTARG" ;;
        h|*) usage; exit 0 ;;
    esac
done

# CANN 环境检查
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d "${HOME}/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME_PATH="${HOME}/Ascend/ascend-toolkit/latest"
    else
        echo "[ERROR] 未检测到 CANN Toolkit，请先 source set_env.sh 或设置 ASCEND_HOME_PATH"
        exit 1
    fi
fi
echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

BUILD_DIR="${SCRIPT_DIR}/build_out"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cd "${BUILD_DIR}"
cmake -DCMAKE_BUILD_TYPE=Release \
      -DVERSION="${VERSION}" \
      -DTARGET="${TARGET}" \
      "${SCRIPT_DIR}"
make -j$(nproc)

echo "[INFO] 构建完成，产物位于: ${BUILD_DIR}"

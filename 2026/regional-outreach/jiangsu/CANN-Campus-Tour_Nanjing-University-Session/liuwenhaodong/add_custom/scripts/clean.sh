#!/bin/bash
#
# 清理 build.sh 与 scripts/run_verify.sh 产生的构建产物
#

set -e

CUR_PATH=$(cd "$(dirname "$0")" && pwd)
PROJ_ROOT=$(cd "${CUR_PATH}/.." && pwd)

rm -rf "${PROJ_ROOT}/build"
rm -rf "${CUR_PATH}/build"

echo "清理完成。"

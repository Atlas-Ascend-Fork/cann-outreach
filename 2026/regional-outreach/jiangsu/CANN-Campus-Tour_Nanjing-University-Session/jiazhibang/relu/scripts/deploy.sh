#!/bin/bash

# ============================================================================
# 将编译产物（算子包）部署到 CANN 安装目录
#
# 用法: bash scripts/deploy.sh [vendor_name]
#   vendor_name 默认为 customize，需与构建时使用的 vendor_name 一致
#
# 效果: 将 build_out 下产物拷贝到 ${ASCEND_HOME_PATH}/opp/vendors/<vendor_name>/
# ============================================================================

set -e

VENDOR_NAME="${1:-customize}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build_out"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "错误: 未设置 ASCEND_HOME_PATH，请先执行: source <CANN安装目录>/set_env.sh"
    exit 1
fi

if [ ! -d "${BUILD_DIR}" ]; then
    echo "错误: 未找到 ${BUILD_DIR}，请先执行 'bash build.sh' 编译"
    exit 1
fi

DEST_DIR="${ASCEND_HOME_PATH}/opp/vendors/${VENDOR_NAME}"
echo "部署算子包: ${BUILD_DIR} -> ${DEST_DIR}"

mkdir -p "${DEST_DIR}"
cp -r "${BUILD_DIR}/." "${DEST_DIR}/"

echo "部署完成，重新加载环境 (source set_env.sh) 后即可使用自定义算子"

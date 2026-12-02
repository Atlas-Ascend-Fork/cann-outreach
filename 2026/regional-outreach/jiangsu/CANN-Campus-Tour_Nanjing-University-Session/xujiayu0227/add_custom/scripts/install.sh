#!/bin/bash
# install.sh —— 自定义算子包部署脚本（对应手册标准模板 scripts/install.sh）
# 用法:
#   bash scripts/install.sh [算子包路径]        # 部署到 CANN 默认算子库（需 root 或对 $ASCEND_HOME_PATH 有写权限）
#   bash scripts/install.sh <pkg.run> -p <dir>  # 部署到自定义路径
# 未指定算子包路径时，自动在 build/ 目录下查找 custom_opp_*.run

set -e

PROJ_DIR=$(cd "$(dirname "$0")/.." && pwd)
BUILD_DIR="${PROJ_DIR}/build"

PKG_PATH="$1"
INSTALL_PATH_OPT=""

if [ -n "${PKG_PATH}" ] && [ "${1: -1}" != "/" ] && [[ "${PKG_PATH}" != -* ]]; then
    shift || true
    # 处理 -p 自定义安装路径参数
    while getopts "p:" opt; do
        case ${opt} in
            p) INSTALL_PATH_OPT="${OPTARG}" ;;
            *) ;;
        esac
    done
fi

# 未显式指定时自动查找编译产物
if [ -z "${PKG_PATH}" ] || [[ "${PKG_PATH}" != *.run ]]; then
    PKG_PATH=$(ls -t ${BUILD_DIR}/*.run 2>/dev/null | head -n 1 || true)
    if [ -z "${PKG_PATH}" ]; then
        PKG_PATH=$(ls -t ${BUILD_DIR}/**/*.run 2>/dev/null | head -n 1 || true)
    fi
fi

if [ -z "${PKG_PATH}" ] || [ ! -f "${PKG_PATH}" ]; then
    echo "[ERROR] 未找到可部署的自定义算子包（custom_opp_*.run）。"
    echo "        请先以 NPU 模式编译：RUN_MODE=npu bash build.sh"
    exit 1
fi

echo "[INFO] 算子包: ${PKG_PATH}"

# 部署前置条件：CANN 环境变量已配置
if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "[WARN] 未检测到 ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME 环境变量，"
    echo "       请先 source ${CANN_INSTALL_DIR:-/usr/local/Ascend}/ascend-toolkit/latest/set_env.sh"
fi

if [ -n "${INSTALL_PATH_OPT}" ]; then
    bash "${PKG_PATH}" --install-path="${INSTALL_PATH_OPT}"
else
    bash "${PKG_PATH}"
fi

echo "[INFO] 自定义算子包部署完成。"

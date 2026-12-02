#!/bin/bash
# install.sh — 安装编译生成的 Relu 自定义算子包
# 用法：bash install.sh <算子包路径>
# 默认会安装 build_out 目录下最新生成的 .run 算子包
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUTPUT_DIR=$(cd "${SCRIPT_DIR}/../build_out" && pwd)

# 算子包路径：取第一个参数，未指定时在 build_out 中查找
OP_PACKAGE=$1
if [ -z "${OP_PACKAGE}" ]; then
    OP_PACKAGE=$(ls -t "${OUTPUT_DIR}"/*.run 2>/dev/null | head -n 1)
    if [ -z "${OP_PACKAGE}" ]; then
        echo "[ERROR] 未在 ${OUTPUT_DIR} 中找到算子包，请先执行 bash build.sh"
        exit 1
    fi
fi

if [ ! -f "${OP_PACKAGE}" ]; then
    echo "[ERROR] 算子包不存在：${OP_PACKAGE}"
    exit 1
fi

echo "[INFO] 正在安装算子包：${OP_PACKAGE}"

# 安装算子包（需要写入 CANN 目录，通常需要 root 或当前用户权限）
chmod +x "${OP_PACKAGE}"
if [ "$(id -u)" == "0" ]; then
    "${OP_PACKAGE}"
else
    "${OP_PACKAGE}" || {
        echo "[ERROR] 安装失败，请检查对 CANN 目录的写权限，或使用 root 用户执行"
        exit 1
    }
fi

echo "[INFO] 算子包安装完成"
echo "[INFO] 请执行 source ${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/bin/setenv.bash 使环境生效"

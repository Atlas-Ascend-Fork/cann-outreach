#!/bin/bash
#
# gcd123 算子包部署脚本：
#   1. 执行编译产物 .run，安装到 $ASCEND_OPP_PATH/vendors/customize/
#   2. 提示设置单算子 API 库路径 LD_LIBRARY_PATH
#
# 用法: bash scripts/install.sh
#
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -z "${ASCEND_OPP_PATH:-}" && -z "${ASCEND_TOOLKIT_INSTALL_DIR:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    for p in /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit; do
        if [[ -f "${p}/set_env.sh" ]]; then
            # shellcheck disable=SC1091
            source "${p}/set_env.sh"
            break
        fi
    done
fi

RUN_PKG="$(find "${ROOT_DIR}/build" -name 'custom_opp_*.run' -print 2>/dev/null | sort | tail -1)"
if [[ -z "${RUN_PKG}" ]]; then
    echo "错误: 未找到编译产物 custom_opp_*.run，请先执行 ./build.sh" >&2
    exit 1
fi

echo "安装算子包: ${RUN_PKG}"
bash "${RUN_PKG}"

OP_API_LIB="${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize/op_api/lib"
export LD_LIBRARY_PATH="${OP_API_LIB}:${LD_LIBRARY_PATH}"

echo ""
echo "部署完成。当前会话已加入: ${OP_API_LIB}"
echo "持久化生效请追加到 shell 环境（如 ~/.bashrc）:"
echo "  export LD_LIBRARY_PATH=${OP_API_LIB}:\${LD_LIBRARY_PATH}"

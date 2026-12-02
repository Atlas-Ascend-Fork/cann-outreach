#!/bin/bash
# 辅助脚本：编译并部署 add_custom 算子包
# 用法: bash scripts/build_and_install.sh [-v <soc_version>]
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

# 1. 编译
bash "${PROJECT_DIR}/build.sh" "$@"

# 2. 部署编译产物（.run 算子包安装到 CANN 目录）
RUN_PACKAGE=$(ls "${PROJECT_DIR}"/build/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -z "${RUN_PACKAGE}" ]; then
    echo "[verify] No .run package found under ${PROJECT_DIR}/build."
    exit 1
fi

echo "[verify] Install package: ${RUN_PACKAGE}"
"${RUN_PACKAGE}"

# 3. 设置自定义算子单算子 API 库路径
CANN_OPP_VENDOR=${ASCEND_OPP_PATH:-/usr/local/Ascend/ascend-toolkit/latest/opp}
export LD_LIBRARY_PATH="${CANN_OPP_VENDOR}/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}"
echo "[verify] Done. LD_LIBRARY_PATH is set for op_api lib."

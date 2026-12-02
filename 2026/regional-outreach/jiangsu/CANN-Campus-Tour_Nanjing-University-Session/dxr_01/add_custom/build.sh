#!/bin/bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   ./build.sh
#
# 构建流程:
#   1. 检查 CANN 环境 (ASCEND_HOME_PATH)
#   2. 调用 scripts/gen_ops_info.py 生成算子原型 add_custom_proto.pb
#   3. cmake + make 编译 host 库 (libadd_custom.so) 与 kernel 库 (add_custom.so)
#   4. 组装算子包到 build/opkg (bin + lib + op_proto)
#
# 前置条件:
#   - 已安装 CANN 工具包 (8.0 及以上版本)
#   - 已执行 source <CANN工具包路径>/set_env.sh
#
# 构建完成后注册算子包:
#   export ASCEND_CUSTOM_OPP_PKG0=<工程根目录>/build/opkg
# =============================================================================

set -e

# 工程根目录
ROOT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${ROOT_DIR}"

# -----------------------------------------------------------------------------
# 1. 环境检查
# -----------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 环境变量 ASCEND_HOME_PATH 未设置。"
    echo "        请先安装 CANN 工具包并执行:"
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

if ! command -v python3 > /dev/null 2>&1; then
    echo "[ERROR] 未找到 python3, 请先安装 Python3。"
    exit 1
fi
if ! command -v cmake > /dev/null 2>&1; then
    echo "[ERROR] 未找到 cmake, 请先安装 cmake (版本 >= 3.13)。"
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. 生成算子原型
# -----------------------------------------------------------------------------
echo "[INFO] 生成算子原型 ..."
rm -rf "${ROOT_DIR}/op_proto"
python3 "${ROOT_DIR}/scripts/gen_ops_info.py" "${ROOT_DIR}" "${ASCEND_HOME_PATH}"

# -----------------------------------------------------------------------------
# 3. 编译 host 库与 kernel 库
# -----------------------------------------------------------------------------
echo "[INFO] 编译算子 ..."
rm -rf "${ROOT_DIR}/build"
mkdir -p "${ROOT_DIR}/build"
cd "${ROOT_DIR}/build"
cmake .. -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}"
make -j"$(nproc)"

# -----------------------------------------------------------------------------
# 4. 组装算子包
# -----------------------------------------------------------------------------
OPKG_DIR="${ROOT_DIR}/build/opkg"
mkdir -p "${OPKG_DIR}/bin" "${OPKG_DIR}/lib" "${OPKG_DIR}/op_proto"
cp "${ROOT_DIR}/build/bin/add_custom.so"            "${OPKG_DIR}/bin/"
cp "${ROOT_DIR}/build/lib/libadd_custom.so"         "${OPKG_DIR}/lib/"
cp "${ROOT_DIR}/build/op_proto/add_custom_proto.pb" "${OPKG_DIR}/op_proto/"

echo ""
echo "[INFO] 构建完成! 算子包位于: ${OPKG_DIR}"
echo "       注册算子包: export ASCEND_CUSTOM_OPP_PKG0=${OPKG_DIR}"

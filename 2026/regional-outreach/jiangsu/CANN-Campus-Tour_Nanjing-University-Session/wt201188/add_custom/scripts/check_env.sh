#!/bin/bash
#
# AddCustom 算子环境检查脚本
# 用法: bash scripts/check_env.sh
# 检查项: CANN 环境变量、NPU 设备、算子包部署
#

PASS=true

echo "=========================================="
echo " 1/3 CANN 环境变量"
echo "=========================================="
if [ -n "${ASCEND_HOME_PATH}" ]; then
    echo "[OK] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
else
    echo "[错误] ASCEND_HOME_PATH 未设置，请先执行: source /usr/local/Ascend/cann/set_env.sh"
    PASS=false
fi
if [ -n "${ASCEND_OPP_PATH}" ]; then
    echo "[OK] ASCEND_OPP_PATH=${ASCEND_OPP_PATH}"
else
    echo "[提示] ASCEND_OPP_PATH 未设置，默认取 /usr/local/Ascend/cann/opp"
    ASCEND_OPP_PATH="/usr/local/Ascend/cann/opp"
fi

echo "=========================================="
echo " 2/3 NPU 设备"
echo "=========================================="
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info || PASS=false
else
    echo "[错误] 未找到 npu-smi 命令，请确认已安装昇腾驱动与固件"
    PASS=false
fi

echo "=========================================="
echo " 3/3 算子包部署"
echo "=========================================="
OP_API_LIB="${ASCEND_OPP_PATH}/vendors/customize/op_api/lib/libcust_opapi.so"
OP_API_INC="${ASCEND_OPP_PATH}/vendors/customize/op_api/include/aclnn_add_custom.h"
if [ -f "${OP_API_LIB}" ]; then
    echo "[OK] ${OP_API_LIB}"
else
    echo "[错误] 未找到单算子 API 动态库: ${OP_API_LIB}"
    echo "       请先在工程根目录执行: ./build.sh -p"
    PASS=false
fi
if [ -f "${OP_API_INC}" ]; then
    echo "[OK] ${OP_API_INC}"
else
    echo "[提示] 未找到 aclnn_add_custom.h（不影响脚本验证，该头文件由构建时自动生成并部署）"
fi

echo "=========================================="
if ${PASS}; then
    echo "环境检查通过"
else
    echo "环境检查未通过，请按上述提示处理"
    exit 1
fi

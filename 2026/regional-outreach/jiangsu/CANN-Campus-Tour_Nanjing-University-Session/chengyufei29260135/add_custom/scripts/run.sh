#!/bin/bash
# add_custom 算子端到端验证脚本:
# 1. 生成测试数据  2. 调用算子执行  3. 对比结果
# 前提: 已通过 build.sh 编译, 且已 source CANN 环境变量
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
BUILD_DIR="${PROJECT_DIR}/build"
OUT_DIR="${BUILD_DIR}/out"

# 1. 生成输入数据
python3 "${SCRIPT_DIR}/gen_data.py"

# 2. 调用算子（aclexeconline 方式, 由 CANN 工具链生成的可执行/调用脚本）
# 编译产物位于 ${BUILD_DIR} 下, 典型为 add_custom 可执行文件
EXEC_FILE=$(find "${BUILD_DIR}" -maxdepth 3 -type f -name "add_custom*" -perm -u+x ! -name "*.o" ! -name "*.a" | head -n 1)
if [ -z "${EXEC_FILE}" ]; then
  echo "未找到编译产物, 请先执行: bash build.sh"
  exit 1
fi

"${EXEC_FILE}" \
  "${SCRIPT_DIR}/x.bin" \
  "${SCRIPT_DIR}/y.bin" \
  "${SCRIPT_DIR}/z_result.bin"

# 3. 校验结果
python3 "${SCRIPT_DIR}/verify_result.py" "${SCRIPT_DIR}/z_result.bin"

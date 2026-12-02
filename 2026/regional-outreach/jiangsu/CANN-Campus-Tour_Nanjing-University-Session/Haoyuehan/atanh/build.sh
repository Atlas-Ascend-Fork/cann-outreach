#!/usr/bin/env bash
# atanh 算子构建入口
# 用法:
#   ./build.sh          构建并生成算子包
#   ./build.sh clean    清理构建产物
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
PACKAGE_DIR="${BUILD_DIR}/packages/atanh"

# ---------- 0. 加载 CANN 环境 ----------
if [[ -n "${ASCEND_HOME_PATH:-}" && -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "${ASCEND_HOME_PATH}/set_env.sh"
else
  for p in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/ascend-toolkit/*; do
    if [[ -f "${p}/set_env.sh" ]]; then
      # shellcheck disable=SC1091
      source "${p}/set_env.sh"
      break
    fi
  done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  echo "[ERROR] 未找到 CANN toolkit, 请先安装并 export ASCEND_HOME_PATH"
  exit 1
fi
echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

# ---------- 1. clean ----------
if [[ "${1:-}" == "clean" ]]; then
  rm -rf "${BUILD_DIR}"
  echo "[INFO] 已清理 ${BUILD_DIR}"
  exit 0
fi

# ---------- 2. 构建全量（op_host + op_kernel） ----------
echo "[INFO] 构建算子工程 ..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"

# ---------- 3. 组装算子包 ----------
echo "[INFO] 生成算子包 -> ${PACKAGE_DIR} ..."
mkdir -p "${PACKAGE_DIR}/op_host" "${PACKAGE_DIR}/op_kernel"
cp "${BUILD_DIR}/op_host/libatanh_host.so" "${PACKAGE_DIR}/op_host/"
cp "${BUILD_DIR}/op_kernel/atanh.kernel"    "${PACKAGE_DIR}/op_kernel/"
cp "${SCRIPT_DIR}/op_host/atanh.proto"      "${PACKAGE_DIR}/"

echo "[OK] 算子包构建完成: ${PACKAGE_DIR}"
echo "[提示] 使用方法: 将 atanh 算子包安装/软链至 \$ASCEND_HOME_PATH 对应自定义算子目录后, 即可按算子名 atanh 调用"

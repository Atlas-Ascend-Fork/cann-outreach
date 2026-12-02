#!/usr/bin/env bash
# InplaceRsqrt 算子构建入口
# 用法：source CANN 环境后执行 bash build.sh（可选：CANN_PATH=/path/to/cann bash build.sh）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# ---------------------------------------------------------------------------
# 1. 定位并加载 CANN 环境
# ---------------------------------------------------------------------------
CANN_PATH="${CANN_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
if [ -f "${CANN_PATH}/set_env.sh" ]; then
  # shellcheck disable=SC1091
  source "${CANN_PATH}/set_env.sh"
else
  echo "[WARN] 未找到 ${CANN_PATH}/set_env.sh，将使用当前 Shell 已有环境"
fi
echo "[INFO] CANN_PATH = ${CANN_PATH}"

# ---------------------------------------------------------------------------
# 2. CMake 配置 + 编译
# ---------------------------------------------------------------------------
BUILD_DIR="${SCRIPT_DIR}/build"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"

# ---------------------------------------------------------------------------
# 3. 打包为 .opkg（若存在 opkg_tool；路径随 CANN 版本可能不同）
# ---------------------------------------------------------------------------
OPKG_TOOL=""
for cand in "${CANN_PATH}/tools/ops/opkg_tool" "${CANN_PATH}/bin/opkg_tool"; do
  if [ -x "${cand}" ]; then OPKG_TOOL="${cand}"; break; fi
done
cand="$(command -v opkg_tool 2>/dev/null || true)"
[ -n "${cand}" ] && [ -x "${cand}" ] && OPKG_TOOL="${cand}"

if [ -n "${OPKG_TOOL}" ]; then
  PKG_DIR="${BUILD_DIR}/package"
  rm -rf "${PKG_DIR}"
  mkdir -p "${PKG_DIR}/op_host" "${PKG_DIR}/op_kernel"
  cp "${BUILD_DIR}/op_host/libinplace_rsqrt_ops.so" "${PKG_DIR}/op_host/"
  cp "${BUILD_DIR}/inplace_rsqrt_kernel.bin" "${PKG_DIR}/op_kernel/"
  "${OPKG_TOOL}" -pack "${PKG_DIR}" -o "${SCRIPT_DIR}/inplace_rsqrt.opkg" -n inplace_rsqrt
  echo "[OK] 已生成算子包: ${SCRIPT_DIR}/inplace_rsqrt.opkg"
else
  echo "[WARN] 未找到 opkg_tool，跳过打包。"
  echo "       Host 库:   ${BUILD_DIR}/op_host/libinplace_rsqrt_ops.so"
  echo "       Kernel 包: ${BUILD_DIR}/inplace_rsqrt_kernel.bin"
fi

echo "[OK] 构建完成。"

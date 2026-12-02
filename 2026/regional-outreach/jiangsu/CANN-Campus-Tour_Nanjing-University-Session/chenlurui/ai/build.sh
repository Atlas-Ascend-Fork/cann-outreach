#!/usr/bin/env bash
# =============================================================================
# add_custom 算子构建入口
#
#   用法:
#     ./build.sh [arch]
#
#   参数:
#     arch : 目标架构，默认 ascend910b（可选 ascend310b 等）
#
#   说明:
#     1) 自动定位 CANN toolkit（优先环境变量 TOOLKIT_HOME / ASCEND_HOME_PATH /
#        ASCEND_HOME，其次常见默认安装路径），并加载 set_env.sh
#     2) cmake + make 生成 host / kernel 产物
#     3) 打包到 build/out/{opproto,tiling,kernel}
#
#   产物:
#     build/out/opproto/libop_proto.so   Host 侧注册 / Tiling
#     build/out/tiling/                  add_custom_tiling.h、add_custom.tiling
#     build/out/kernel/add_custom.o      按架构编译的 Kernel
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH="${1:-ascend910b}"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "[build.sh] 目标架构: ${ARCH}"
echo "[build.sh] 工程目录: ${SCRIPT_DIR}"

# 1) 定位 CANN toolkit 并加载环境
TOOLKIT_HOME="${TOOLKIT_HOME:-${ASCEND_HOME_PATH:-${ASCEND_HOME:-}}}"
if [[ -z "${TOOLKIT_HOME}" ]]; then
  # 常见默认路径
  for cand in \
    "/usr/local/Ascend/ascend-toolkit/latest" \
    "${HOME}/Ascend/ascend-toolkit/latest" \
    "/usr/local/Ascend/ascend-toolkit/8.0.RC2" \
    "/usr/local/Ascend/ascend-toolkit/8.0.RC1"; do
    if [[ -d "${cand}" ]]; then
      TOOLKIT_HOME="${cand}"
      break
    fi
  done
fi
if [[ -z "${TOOLKIT_HOME}" || ! -d "${TOOLKIT_HOME}" ]]; then
  echo "[build.sh][ERROR] 未找到 CANN toolkit。" >&2
  echo "                 请设置环境变量 ASCEND_HOME 或 ASCEND_HOME_PATH，" >&2
  echo "                 或 export TOOLKIT_HOME=<toolkit 路径> 后重试。" >&2
  exit 1
fi

# 加载 CANN 环境变量（若存在 set_env.sh）
if [[ -f "${TOOLKIT_HOME}/set_env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${TOOLKIT_HOME}/set_env.sh"
fi

echo "[build.sh] CANN toolkit: ${TOOLKIT_HOME}"

# 2) 配置 + 构建
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DARCH="${ARCH}" \
      -DTOOLKIT_HOME="${TOOLKIT_HOME}"

NPROC="$(nproc 2>/dev/null || echo 4)"
cmake --build "${BUILD_DIR}" --target all -j"${NPROC}"

# 3) 提示产物
echo ""
echo "[build.sh] 构建完成，算子产物位于: ${BUILD_DIR}/out"
find "${BUILD_DIR}/out" -type f | sort
echo "[build.sh] 完成。"

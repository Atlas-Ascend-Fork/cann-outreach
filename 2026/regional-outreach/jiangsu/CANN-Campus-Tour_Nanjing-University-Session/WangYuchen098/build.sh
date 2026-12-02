#!/bin/bash
# ============================================================================
# AddCustom 算子构建入口
# ----------------------------------------------------------------------------
# 流程：环境检查 -> cmake 配置 -> 编译 Host 库与 Kernel 二进制 -> 打包算子包
#
# 用法：
#   bash build.sh                      # 默认目标 SOC ascend910b
#   bash build.sh --soc=ascend910b3    # 指定 SOC
#   bash build.sh -j8                  # 指定并行编译线程数
#   bash build.sh --make_clean         # 清理 build/ build_out/
#   bash build.sh --list-socs          # 查看支持的 SOC
#   bash build.sh --install            # 编译完成后安装算子包（需写权限）
# ============================================================================
set -e

SUPPORT_COMPUTE_UNITS=("ascend910b" "ascend910b3")
DEFAULT_COMPUTE_UNIT="ascend910b"

BASE_PATH=$(
  cd "$(dirname $0)"
  pwd
)
BUILD_PATH="${BASE_PATH}/build"
BUILD_OUT_PATH="${BASE_PATH}/build_out"

CORE_NUMS=$(nproc 2>/dev/null || echo 4)
if [ "${CORE_NUMS}" -gt 8 ]; then
  CORE_NUMS=8
fi

usage() {
  echo "Build script for add_custom operator"
  echo ""
  echo "Usage: bash build.sh [OPTIONS]"
  echo ""
  echo "Options:"
  echo "  -h, --help              Print this help message"
  echo "  --list-socs             List supported SoC versions"
  echo "  -j[n]                   Compile thread nums, default is ${CORE_NUMS}, eg: -j8"
  echo "  --soc=soc_version       Compile for specified SoC (${SUPPORT_COMPUTE_UNITS[*]})"
  echo "  --make_clean            Clean build artifacts"
  echo "  --install               Install the generated operator package after build"
  echo ""
  echo "Examples:"
  echo "  bash build.sh --soc=ascend910b -j8"
  echo "  bash build.sh --make_clean"
}

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

info() {
  echo "[INFO] $*"
}

check_compute_unit() {
  local unit="$1"
  for support_unit in "${SUPPORT_COMPUTE_UNITS[@]}"; do
    if [[ "${unit}" == "${support_unit}" ]]; then
      return 0
    fi
  done
  return 1
}

clean_all() {
  if [ -d "${BUILD_PATH}" ]; then
    echo "Cleaning ${BUILD_PATH} ..."
    rm -rf "${BUILD_PATH:?}"/*
  fi
  if [ -d "${BUILD_OUT_PATH}" ]; then
    echo "Cleaning ${BUILD_OUT_PATH} ..."
    rm -rf "${BUILD_OUT_PATH:?}"/*
  fi
}

THREAD_NUM=${CORE_NUMS}
COMPUTE_UNIT="${DEFAULT_COMPUTE_UNIT}"
ENABLE_CLEAN=FALSE
ENABLE_INSTALL=FALSE

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --list-socs)
      echo "Supported SoC versions:"
      for soc in "${SUPPORT_COMPUTE_UNITS[@]}"; do
        echo "  - ${soc}"
      done
      exit 0
      ;;
    -j*)
      THREAD_NUM="${1:2}"
      [ -z "${THREAD_NUM}" ] && THREAD_NUM=${CORE_NUMS}
      shift
      ;;
    --soc=*)
      COMPUTE_UNIT="${1#*=}"
      shift
      ;;
    --make_clean)
      ENABLE_CLEAN=TRUE
      shift
      ;;
    --install)
      ENABLE_INSTALL=TRUE
      shift
      ;;
    *)
      echo "[ERROR] Invalid option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [ "${ENABLE_CLEAN}" = "TRUE" ]; then
  clean_all
  exit 0
fi

# ---------------------------------------------------------------------------
# 1) CANN 环境
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
  if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    info "ASCEND_HOME_PATH 未设置，尝试默认安装路径 /usr/local/Ascend/ascend-toolkit/latest"
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
  else
    die "ASCEND_HOME_PATH 未设置，请先执行: source <CANN安装目录>/set_env.sh"
  fi
fi
[ -f "${ASCEND_HOME_PATH}/set_env.sh" ] && source "${ASCEND_HOME_PATH}/set_env.sh"
info "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

COMPUTE_UNIT=$(echo "${COMPUTE_UNIT}" | tr '[:upper:]' '[:lower:]')
if ! check_compute_unit "${COMPUTE_UNIT}"; then
  die "不支持的 SOC: ${COMPUTE_UNIT}，可选: ${SUPPORT_COMPUTE_UNITS[*]}（--list-socs 查看）"
fi

# ---------------------------------------------------------------------------
# 2) 配置
# ---------------------------------------------------------------------------
mkdir -p "${BUILD_PATH}"
[ -f "${BUILD_PATH}/CMakeCache.txt" ] && rm -f "${BUILD_PATH}/CMakeCache.txt"

echo "----------------------------------------------------------------"
info "Configuring project ... (soc=${COMPUTE_UNIT})"
cd "${BUILD_PATH}"
cmake -DASCEND_COMPUTE_UNIT="${COMPUTE_UNIT}" ..

# ---------------------------------------------------------------------------
# 3) 编译：Host 库 + Kernel 二进制 + 算子包
# ---------------------------------------------------------------------------
echo "----------------------------------------------------------------"
info "Building with ${THREAD_NUM} threads ..."
cmake --build . --target all binary package -- -j "${THREAD_NUM}"

KERNEL_OBJ=$(find "${BUILD_PATH}/op_kernel/ascendc_kernels/binary/${COMPUTE_UNIT}" -name "*.o" 2>/dev/null | head -1)
[ -n "${KERNEL_OBJ}" ] || die "Kernel 二进制未生成: ${BUILD_PATH}/op_kernel/ascendc_kernels/binary/${COMPUTE_UNIT}"
info "Kernel binary: ${KERNEL_OBJ}"

PKG_PATH=$(ls "${BUILD_PATH}"/custom_opp_*.run 2>/dev/null | head -1)
if [ -z "${PKG_PATH}" ] || [ ! -s "${PKG_PATH}" ]; then
  die "算子包未生成，请检查上面的编译日志"
fi
info "Operator package: ${PKG_PATH}"

# ---------------------------------------------------------------------------
# 4) 可选安装
# ---------------------------------------------------------------------------
if [ "${ENABLE_INSTALL}" = "TRUE" ]; then
  echo "----------------------------------------------------------------"
  info "Installing operator package ..."
  bash "${PKG_PATH}" || die "算子包安装失败（通常是权限问题，可改用 sudo）"
  info "Installed. 新开终端或重新 source set_env.sh 后生效。"
fi

echo "----------------------------------------------------------------"
info "Build finished."

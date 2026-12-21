#!/bin/bash
# ---------------------------------------------------------------------------
# build.sh - add_custom 自定义算子构建入口
#
# 用法:
#   bash build.sh                 # 配置 + 编译 + 打包（默认 soc=ascend910b）
#   bash build.sh -j8             # 指定编译线程数（默认取 CPU 核数，上限 8）
#   bash build.sh --make_clean   # 清理 build/ 与 build_out/
#   bash build.sh -h|--help     # 帮助
#
# 环境:
#   ASCEND_HOME_PATH  指向 CANN 安装根目录（缺省回退 /usr/local/Ascend/cann）
# ---------------------------------------------------------------------------
set -e

export BASE_PATH=$(cd "$(dirname "$0")" && pwd)
export BUILD_PATH="${BASE_PATH}/build"
export BUILD_OUT_PATH="${BASE_PATH}/build_out"

CORE_NUMS=$(grep -c "^processor" /proc/cpuinfo 2>/dev/null || echo 4)
if [ "${CORE_NUMS}" -gt 8 ]; then
  CORE_NUMS=8
fi

usage() {
  echo "Build script for add_custom operator (Ascend C, float16/ND/[N2,N1])"
  echo ""
  echo "Usage: bash build.sh [OPTIONS]"
  echo ""
  echo "Options:"
  echo "  -h, --help              显示本帮助"
  echo "  -j[n]                   编译线程数，默认 ${CORE_NUMS}，如 -j8"
  echo "  -c <soc>                 目标芯片，默认 ascend910b，如 -c ascend910"
  echo "  --make_clean             清理构建产物"
  echo ""
  echo "Examples:"
  echo "  bash build.sh             # 完整构建并生成 custom_opp_*.run 安装包"
  echo "  bash build.sh -j4 -c ascend910"
  echo "  bash build.sh --make_clean"
  echo ""
  echo "构建完成后安装算子包："
  echo "  bash ${BUILD_PATH}/custom_opp_add_custom_*.run --install-path=\${ASCEND_HOME_PATH}/opp"
  echo "验证方法见 README.md 与 scripts/ 目录。"
}

clean_build() {
  rm -rf "${BUILD_PATH}" "${BUILD_OUT_PATH}"
  echo "[build] cleaned ${BUILD_PATH} and ${BUILD_OUT_PATH}"
}

THREAD_NUM=${CORE_NUMS}
COMPUTE_UNIT="ascend910b"
ENABLE_CLEAN=FALSE

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    -j*)
      THREAD_NUM="${1:2}"
      [ -z "${THREAD_NUM}" ] && THREAD_NUM=${CORE_NUMS}
      shift
      ;;
    -c)
      COMPUTE_UNIT="$2"
      shift 2
      ;;
    --make_clean)
      ENABLE_CLEAN=TRUE
      shift
      ;;
    -*)
      echo "[ERROR] 无效选项: $1"
      usage
      exit 1
      ;;
    *)
      echo "[ERROR] 意外参数: $1"
      usage
      exit 1
      ;;
  esac
done

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  echo "[WARN] ASCEND_HOME_PATH 未设置，回退到 /usr/local/Ascend/cann"
  export ASCEND_HOME_PATH=/usr/local/Ascend/cann
fi
export PATH="${ASCEND_HOME_PATH}/bin:${PATH}"

if [ "${ENABLE_CLEAN}" = "TRUE" ]; then
  clean_build
  exit 0
fi

mkdir -p "${BUILD_PATH}"
rm -f "${BUILD_PATH}/CMakeCache.txt"

echo "----------------------------------------------------------------"
echo "[INFO] 配置工程 (SoC: ${COMPUTE_UNIT}, ASCEND_HOME_PATH: ${ASCEND_HOME_PATH})"
cd "${BUILD_PATH}" && cmake -DASCEND_COMPUTE_UNIT="${COMPUTE_UNIT}" ..

echo "----------------------------------------------------------------"
echo "[INFO] 编译打包（${THREAD_NUM} 线程）..."
cmake --build . --target all binary package install -- -j "${THREAD_NUM}"

# 构建产物自检：kernel 二进制与安装包必须存在且非空
KERNEL_O=$(find "${BUILD_PATH}/op_kernel" -name "*.o" 2>/dev/null | head -1)
if [ -z "${KERNEL_O}" ]; then
  echo "[ERROR] 未找到 kernel 二进制产物"
  exit 1
fi

PKG_PATH=$(ls "${BUILD_PATH}"/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -z "${PKG_PATH}" ] || [ ! -s "${PKG_PATH}" ]; then
  echo "[ERROR] 未找到或安装包为空"
  exit 1
fi

echo "----------------------------------------------------------------"
echo "[INFO] 构建成功!"
echo "[INFO] Kernel 二进制: ${KERNEL_O}"
echo "[INFO] 安装包        : ${PKG_PATH}"
echo "[INFO] 安装命令     : bash ${PKG_PATH} --install-path=${ASCEND_HOME_PATH}/opp"
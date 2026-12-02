#!/bin/bash
# ============================================================================
# atanh 算子构建脚本（构建入口）
#
# 用法：
#   bash build.sh               # 构建算子包（soc: ascend910b）
#   bash build.sh -j8           # 8 线程构建
#   bash build.sh -i            # 构建并安装算子包到 $ASCEND_HOME_PATH/opp
#   bash build.sh -e            # 构建 + 安装 + 运行 scripts/ 端到端验证（需 NPU）
#   bash build.sh --make_clean  # 清理构建产物
#   bash build.sh -h            # 帮助
#
# 前置条件：
#   - 已安装 CANN 工具包，并设置 ASCEND_HOME_PATH（未设置时回退 /usr/local/Ascend/cann）
#   - -e 选项另需：可用 NPU（npu-smi info 可见）、Python3 + numpy
# ============================================================================
set -e

export BASE_PATH=$(
  cd "$(dirname $0)"
  pwd
)
export BUILD_PATH="${BASE_PATH}/build"
export BUILD_OUT_PATH="${BASE_PATH}/build_out"

CORE_NUMS=$(cat /proc/cpuinfo | grep "processor" | wc -l)
if [ ${CORE_NUMS} -gt 8 ]; then
  CORE_NUMS=8
fi

usage() {
  echo "Build script for atanh operator"
  echo "Usage: bash build.sh [OPTIONS]"
  echo ""
  echo "Options:"
  echo "  -h, --help              Print this help message"
  echo "  -j[n]                   Compile thread nums, default is ${CORE_NUMS}, eg: -j8"
  echo "  -i, --install           Build and install operator package to \$ASCEND_HOME_PATH/opp"
  echo "  -e, --example           Build, install and run end-to-end verification in scripts/ (requires NPU)"
  echo "  --make_clean            Clean build artifacts"
  echo ""
  echo "Examples:"
  echo "  bash build.sh           # Build operator package (soc: ascend910b)"
  echo "  bash build.sh -i        # Build and install operator package"
  echo "  bash build.sh -e        # Full flow: build + install + NPU verification"
  echo "  bash build.sh --make_clean"
}

clean_build() {
  if [ -d "${BUILD_PATH}" ]; then
    echo "Cleaning build directory..."
    rm -rf ${BUILD_PATH}/*
  fi
}

clean_build_out() {
  if [ -d "${BUILD_OUT_PATH}" ]; then
    echo "Cleaning build_out directory..."
    rm -rf ${BUILD_OUT_PATH}/*
  fi
}

THREAD_NUM=${CORE_NUMS}
COMPUTE_UNIT="ascend910b"
ENABLE_CLEAN=FALSE
RUN_INSTALL=FALSE
RUN_EXAMPLE=FALSE

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    -j*)
      THREAD_NUM="${1:2}"
      if [ -z "${THREAD_NUM}" ]; then
        THREAD_NUM=${CORE_NUMS}
      fi
      shift
      ;;
    -i|--install)
      RUN_INSTALL=true
      shift
      ;;
    -e|--example)
      RUN_EXAMPLE=true
      shift
      ;;
    --make_clean)
      ENABLE_CLEAN=TRUE
      shift
      ;;
    -*)
      echo "[ERROR] Invalid option: $1"
      usage
      exit 1
      ;;
    *)
      echo "[ERROR] Unexpected argument: $1"
      usage
      exit 1
      ;;
  esac
done

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  echo "[WARN] ASCEND_HOME_PATH is not set, fallback to /usr/local/Ascend/cann"
  export ASCEND_HOME_PATH=/usr/local/Ascend/cann
fi

if [ "$ENABLE_CLEAN" = "TRUE" ]; then
  clean_build
  clean_build_out
  exit 0
fi

CMAKE_ARGS="-DASCEND_COMPUTE_UNIT=$COMPUTE_UNIT"

if [ ! -d "${BUILD_PATH}" ]; then
  mkdir -p "${BUILD_PATH}"
fi

[ -f "${BUILD_PATH}/CMakeCache.txt" ] && rm -f ${BUILD_PATH}/CMakeCache.txt

echo "----------------------------------------------------------------"
echo "[INFO] Configuring project..."
echo "[INFO] CMAKE_ARGS: ${CMAKE_ARGS}"
cd "${BUILD_PATH}" && cmake ${CMAKE_ARGS} ..

echo "----------------------------------------------------------------"
echo "[INFO] Building project with ${THREAD_NUM} threads..."
cmake --build . --target all binary package install -- -j ${THREAD_NUM}

KERNEL_O=$(find ${BUILD_PATH}/op_kernel/ascendc_kernels/binary/${COMPUTE_UNIT} -name "*.o" 2>/dev/null | head -1)
if [ -z "$KERNEL_O" ]; then
    echo "[ERROR] Kernel binary not found"
    exit 1
fi

PKG_PATH=$(ls "${BUILD_PATH}"/custom_opp_*.run 2>/dev/null | head -n 1)
if [ -z "$PKG_PATH" ] || [ ! -f "$PKG_PATH" ] || [ ! -s "$PKG_PATH" ]; then
    echo "[ERROR] Package not found or empty"
    exit 1
fi

echo "----------------------------------------------------------------"
echo "[INFO] Build completed successfully!"
echo "[INFO] Kernel binary: ${KERNEL_O}"
echo "[INFO] Package: ${PKG_PATH}"

install_package() {
  echo "----------------------------------------------------------------"
  echo "[INFO] Installing operator package to ${ASCEND_HOME_PATH}/opp ..."
  bash "${PKG_PATH}" --install-path="${ASCEND_HOME_PATH}/opp"
  echo "[INFO] Install completed."
}

if [ "$RUN_INSTALL" = true ] || [ "$RUN_EXAMPLE" = true ]; then
  install_package
fi

if [ "$RUN_EXAMPLE" = true ]; then
  echo "----------------------------------------------------------------"
  echo "[INFO] Running end-to-end verification (scripts/)..."
  cd "${BASE_PATH}/scripts"
  bash run.sh
  EXAMPLE_RESULT=$?
  cd - > /dev/null
  if [ ${EXAMPLE_RESULT} -ne 0 ]; then
    echo "[ERROR] Verification failed"
    exit 1
  fi
  echo "[INFO] Verification completed successfully!"
fi

echo "[INFO] Next step (if not using -i/-e): bash ${PKG_PATH} --install-path=${ASCEND_HOME_PATH}/opp"

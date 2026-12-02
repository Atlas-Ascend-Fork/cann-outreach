#!/bin/bash
# ==========================================================================================
# Atanh 算子编译入口脚本
# 用法: bash build.sh -v <SoC版本> [-j<线程数>]
# 示例: bash build.sh -v Ascend910B4
# ==========================================================================================
set -e

# 获取脚本所在目录的绝对路径
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build_out"
THREAD_NUM=8

# ---------------------------- 参数解析 ----------------------------
usage() {
  echo "用法: bash build.sh -v <SoC版本> [-j<线程数>]"
  echo "  -v  SoC 版本，如 Ascend910B4、Ascend310B1（必选）"
  echo "  -j  编译线程数，默认 8（可选）"
  exit 1
}

while getopts "v:j:h" OPT; do
  case "${OPT}" in
    v) SOC_VERSION=${OPTARG} ;;
    j) THREAD_NUM=${OPTARG} ;;
    h) usage ;;
    *) usage ;;
  esac
done

if [ -z "${SOC_VERSION}" ]; then
  echo "[ERROR] 未指定 SoC 版本，请使用: bash build.sh -v Ascend910B4"
  exit 1
fi

# ---------------------------- 环境准备 ----------------------------
# 若未 source CANN 环境变量，则尝试自动寻找 toolkit 并 source
if [ -z "${ASCEND_HOME_PATH}" ]; then
  for d in /usr/local/Ascend/ascend-toolkit/latest \
           ${HOME}/Ascend/ascend-toolkit/latest; do
    if [ -f "${d}/set_env.sh" ]; then
      source "${d}/set_env.sh"
      break
    fi
  done
fi
if [ -z "${ASCEND_HOME_PATH}" ]; then
  echo "[ERROR] 未找到 CANN toolkit，请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
  exit 1
fi

echo "[INFO] SoC_VERSION  = ${SOC_VERSION}"
echo "[INFO] CANN_PATH    = ${ASCEND_HOME_PATH}"

# ---------------------------- 编译 ----------------------------
# 清理旧的编译产物
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cd "${SCRIPT_DIR}"
cmake -B "${BUILD_DIR}" \
      -DSOC_VERSION="${SOC_VERSION}" \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"${THREAD_NUM}"

echo "[INFO] 编译完成，产物目录: ${BUILD_DIR}"
exit 0

#!/bin/bash
# =============================================================================
# gcd123 自定义算子一键生成 + 编译脚本
#
# 用法：
#   bash build.sh                 # 默认 Ascend910B1
#   SOC_VERSION=Ascend310P3 bash build.sh
#   bash build.sh --install       # 编译完成后自动安装自定义算子包
#   bash build.sh --clean         # 只清理中间产物
#
# 也可以走 CMake 入口（效果等价）：
#   cmake -S . -B build && cmake --build build
#
# 依赖：已 source CANN 的 set_env.sh（ASCEND_HOME_PATH 可用），且包含 msopgen
# =============================================================================
set -e

SOC_VERSION="${SOC_VERSION:-Ascend910B1}"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_ROOT="${WORK_DIR}/build"
PROJ_DIR="${BUILD_ROOT}/gcd123_opp"

DO_INSTALL=0
for arg in "$@"; do
    case "${arg}" in
        --install) DO_INSTALL=1 ;;
        --clean)
            rm -rf "${BUILD_ROOT}"
            echo "[INFO] 已清理 ${BUILD_ROOT}"
            exit 0
            ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] 不支持的参数：${arg}"
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------- 0. 环境检查
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH，请先执行："
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

MSOPGEN="$(command -v msopgen || true)"
if [ -z "${MSOPGEN}" ]; then
    for candidate in \
        "${ASCEND_HOME_PATH}/bin/msopgen" \
        "${ASCEND_HOME_PATH}/python/site-packages/bin/msopgen" \
        "${ASCEND_HOME_PATH}/tools/msopgen/msopgen.py"; do
        if [ -f "${candidate}" ]; then
            MSOPGEN="${candidate}"
            break
        fi
    done
fi
if [ -z "${MSOPGEN}" ]; then
    echo "[ERROR] 找不到 msopgen，请确认 CANN 安装完整且已 source set_env.sh"
    exit 1
fi
echo "[INFO] SOC_VERSION = ${SOC_VERSION}"
echo "[INFO] msopgen    = ${MSOPGEN}"

# ------------------------------------------------- 1. 由算子原型 json 生成工程
rm -rf "${PROJ_DIR}"
mkdir -p "${BUILD_ROOT}"
"${MSOPGEN}" gen -i "${WORK_DIR}/scripts/gcd123.json" \
                 -c "ai_core-${SOC_VERSION}" \
                 -lan cpp \
                 -out "${PROJ_DIR}"

if [ ! -f "${PROJ_DIR}/build.sh" ]; then
    echo "[ERROR] msopgen 未生成 ${PROJ_DIR}/build.sh，请检查 CANN 版本与 json 内容"
    exit 1
fi

# ------------------------------------------- 2. 用本目录的实现替换脚手架模板代码
# 生成的 op_host / op_kernel 里是空实现，必须整体替换，否则会重复定义 OpDef
rm -f "${PROJ_DIR}"/op_host/*.cpp "${PROJ_DIR}"/op_host/*.h
rm -f "${PROJ_DIR}"/op_kernel/*.cpp "${PROJ_DIR}"/op_kernel/*.h

cp "${WORK_DIR}/op_host/gcd123.cpp"        "${PROJ_DIR}/op_host/"
cp "${WORK_DIR}/op_host/gcd123_tiling.h"   "${PROJ_DIR}/op_host/"
cp "${WORK_DIR}/op_kernel/gcd123.cpp"      "${PROJ_DIR}/op_kernel/"

echo "[INFO] 已替换 op_host / op_kernel 实现"

# --------------------------------------------------------------- 3. 编译算子包
cd "${PROJ_DIR}"
bash build.sh

RUN_PKG="$(ls -1 "${PROJ_DIR}"/build_out/custom_opp_*.run 2>/dev/null | head -n 1 || true)"
if [ -z "${RUN_PKG}" ]; then
    echo "[ERROR] 未生成 custom_opp_*.run，请查看上面的编译日志"
    exit 1
fi
echo "[INFO] 编译产物：${RUN_PKG}"

# ------------------------------------------------------- 4. 可选：安装到 OPP 目录
if [ "${DO_INSTALL}" -eq 1 ]; then
    echo "[INFO] 开始安装自定义算子包（若无写权限请加 sudo）"
    "${RUN_PKG}" --quiet
    echo "[INFO] 安装完成，可用如下方式查看："
    echo "       ls \${ASCEND_HOME_PATH}/opp/vendors/customize/op_impl/ai_core/tbe/kernel/"
else
    echo "[INFO] 如需安装：${RUN_PKG} --quiet"
fi

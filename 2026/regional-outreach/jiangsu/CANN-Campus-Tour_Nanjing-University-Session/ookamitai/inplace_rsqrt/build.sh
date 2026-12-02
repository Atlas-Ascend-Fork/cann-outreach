#!/bin/bash
# ============================================================================
# InplaceRsqrt — 构建入口
#
# 用法:
#   bash build.sh                      # 默认架构 dav-2201(Atlas A2)，自动线程数
#   bash build.sh -j8                  # 指定编译线程数
#   bash build.sh --arch dav-3510      # 指定 NPU 架构（Atlas A5）
#   bash build.sh --no-vrsqrt          # 改用等价向量实现 Sqrt+Reciprocal
#   bash build.sh --clean              # 清理构建目录后退出
#   bash build.sh --run                # 编译后直接跑端到端测试（scripts/run_test.sh）
#
# 产物: build/inplace_rsqrt
# ============================================================================
set -euo pipefail

BASE_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_PATH="${BASE_PATH}/build"

NPU_ARCH="dav-2201"
USE_VRSQRT="ON"
RUN_TEST=0
DO_CLEAN=0

if command -v nproc >/dev/null 2>&1; then
    THREAD_NUM="$(nproc)"
else
    THREAD_NUM=4
fi
[ "${THREAD_NUM}" -gt 8 ] && THREAD_NUM=8

die() { echo "[ERROR] $*" >&2; exit 1; }

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)    usage; exit 0 ;;
        -j*)          THREAD_NUM="${1:2}"; [ -n "${THREAD_NUM}" ] || THREAD_NUM=4; shift ;;
        --arch)       NPU_ARCH="${2:-}"; [ -n "${NPU_ARCH}" ] || die "--arch 需要参数"; shift 2 ;;
        --arch=*)     NPU_ARCH="${1#*=}"; shift ;;
        --no-vrsqrt)  USE_VRSQRT="OFF"; shift ;;
        --clean)      DO_CLEAN=1; shift ;;
        --run)        RUN_TEST=1; shift ;;
        *)            die "未知参数: $1（-h 查看用法）" ;;
    esac
done

if [ "${DO_CLEAN}" -eq 1 ]; then
    rm -rf "${BUILD_PATH}"
    echo "[INFO] 已清理 ${BUILD_PATH}"
    exit 0
fi

echo "=== [1/2] 检查 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source <CANN安装路径>/set_env.sh"
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[INFO] NPU_ARCH = ${NPU_ARCH}, USE_VRSQRT = ${USE_VRSQRT}, -j${THREAD_NUM}"

echo "=== [2/2] 编译 ==="
mkdir -p "${BUILD_PATH}"
cd "${BUILD_PATH}"
cmake .. -DNPU_ARCH="${NPU_ARCH}" -DUSE_VRSQRT="${USE_VRSQRT}" || die "cmake 配置失败"
cmake --build . -- -j"${THREAD_NUM}" || die "编译失败"

[ -f "${BUILD_PATH}/inplace_rsqrt" ] || die "未生成可执行文件 ${BUILD_PATH}/inplace_rsqrt"
echo "[INFO] 编译完成: ${BUILD_PATH}/inplace_rsqrt"

if [ "${RUN_TEST}" -eq 1 ]; then
    echo "=== 运行端到端测试 ==="
    bash "${BASE_PATH}/scripts/run_test.sh" --skip-build
fi

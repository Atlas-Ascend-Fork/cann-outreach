#!/usr/bin/env bash
#
# build.sh — Relu 算子构建脚本（Linux + CANN 环境）
#
# 功能：
#   1. 检查 CANN 工具链环境（ascendc nvcc）
#   2. 构建 kernel_direct_call 核函数直接调用验证工程
#   3. 可选：构建完成后运行验证程序，与 CPU 参考结果比对
#
# 用法：
#   ./build.sh                    # 仅构建
#   ./build.sh -r                 # 构建并运行验证程序（需昇腾硬件）
#   ./build.sh -c /path/to/cann   # 指定 CANN 工具链路径（也可用环境变量 CANN_PATH）
#   ./build.sh -h                 # 显示帮助
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/kernel_direct_call"
BUILD_DIR="${SRC_DIR}/build"
CANN_PATH="${CANN_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
RUN_AFTER_BUILD=0

usage() {
    cat <<EOF
用法: $0 [选项]

  -c, --cann-path <dir>   指定 CANN 工具链路径（默认: ${CANN_PATH}）
  -r, --run               构建成功后运行验证程序 relu_main
  -h, --help              显示本帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--cann-path)
            [[ $# -ge 2 ]] || { echo "[错误] $1 需要一个参数"; exit 1; }
            CANN_PATH="$2"; shift 2 ;;
        -r|--run)
            RUN_AFTER_BUILD=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "[错误] 未知参数: $1"; usage; exit 1 ;;
    esac
done

# ---------------- 1. 环境检查 ----------------
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "[错误] AscendC 编译器仅支持 Linux 环境，请在装有 CANN 的 Linux 主机上运行本脚本"
    exit 1
fi
if [[ ! -d "${CANN_PATH}" ]]; then
    echo "[错误] CANN 路径不存在: ${CANN_PATH}"
    echo "       请通过 ./build.sh -c /path/to/ascend-toolkit/<version> 指定正确路径"
    exit 1
fi
if [[ ! -x "${CANN_PATH}/bin/nvcc" ]]; then
    echo "[错误] 未找到 ${CANN_PATH}/bin/nvcc，请确认 CANN 安装完整"
    exit 1
fi

# ---------------- 2. 构建 ----------------
echo "==> 构建核函数直接调用验证工程"
echo "    源码目录: ${SRC_DIR}"
echo "    CANN 路径: ${CANN_PATH}"

mkdir -p "${BUILD_DIR}"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCANN_PATH="${CANN_PATH}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "==> 构建完成: ${BUILD_DIR}/relu_main"

# ---------------- 3. 可选运行 ----------------
if [[ ${RUN_AFTER_BUILD} -eq 1 ]]; then
    echo "==> 运行验证程序"
    "${BUILD_DIR}/relu_main"
fi

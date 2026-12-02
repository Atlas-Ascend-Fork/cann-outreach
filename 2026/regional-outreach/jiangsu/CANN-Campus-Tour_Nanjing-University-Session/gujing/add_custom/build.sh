#!/usr/bin/env bash
# =============================================================================
# add_custom 算子构建入口
#
# 用法：
#   ./build.sh                # 默认 NPU 真机模式，目标 Ascend910B1
#   ./build.sh cpu            # CPU 仿真模式（不依赖 NPU 设备，可直接跑通精度）
#   ./build.sh npu Ascend310P3
#   ./build.sh clean          # 清理构建目录
#   ./build.sh check          # 仅执行交付结构自检（scripts/check_delivery.py）
#
# 环境要求：
#   - 已安装 Ascend-cann-toolkit（含 compiler/tikcpp/ascendc_kernel_cmake）
#   - 已执行 source ${ASCEND_HOME_PATH}/set_env.sh
#   - cmake >= 3.16、g++ >= 7.3
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

RUN_MODE="${1:-npu}"
SOC_VERSION="${2:-Ascend910B1}"

log() { printf '\033[1;34m[build]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; }

# ------------------------------------------------------------------ 子命令
case "${RUN_MODE}" in
    clean)
        log "清理构建目录 ${BUILD_DIR}"
        rm -rf "${BUILD_DIR}"
        log "完成"
        exit 0
        ;;
    check)
        log "执行交付结构自检"
        python3 "${SCRIPT_DIR}/scripts/check_delivery.py" --root "${SCRIPT_DIR}" --strict
        exit $?
        ;;
    cpu|sim|npu)
        ;;
    *)
        err "未知运行模式：${RUN_MODE}（可选 cpu / sim / npu / clean / check）"
        exit 1
        ;;
esac

# ------------------------------------------------------------------ 环境检查
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for candidate in "/usr/local/Ascend/ascend-toolkit/latest" "${HOME}/Ascend/ascend-toolkit/latest"; do
        if [[ -f "${candidate}/set_env.sh" ]]; then
            log "未检测到 ASCEND_HOME_PATH，尝试加载 ${candidate}/set_env.sh"
            # shellcheck disable=SC1090
            source "${candidate}/set_env.sh"
            export ASCEND_HOME_PATH="${candidate}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}" ]]; then
    err "未找到 CANN 环境，请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
log "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

command -v cmake >/dev/null 2>&1 || { err "未找到 cmake，请安装 cmake >= 3.16"; exit 1; }

# ------------------------------------------------------------------ 构建
log "RUN_MODE = ${RUN_MODE}, SOC_VERSION = ${SOC_VERSION}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DRUN_MODE="${RUN_MODE}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"

cmake --build . -j "$(nproc 2>/dev/null || echo 4)"

if [[ -x "${BUILD_DIR}/add_custom_main" ]]; then
    log "构建成功：${BUILD_DIR}/add_custom_main"
else
    err "构建产物缺失：${BUILD_DIR}/add_custom_main"
    exit 1
fi

# ------------------------------------------------------------------ 提示
cat <<EOF

下一步：
  # 1) 生成测试数据（可选，驱动也会内置生成一份）
  python3 ${SCRIPT_DIR}/scripts/gen_data.py --n2 32 --n1 1024 --out ${SCRIPT_DIR}/output

  # 2) 运行算子
  ${BUILD_DIR}/add_custom_main --n2=32 --n1=1024

  # 3) 校验结果（驱动已内置校验；落盘后可再次独立校验）
  ${BUILD_DIR}/add_custom_main --n2=32 --n1=1024 --dump-dir=${SCRIPT_DIR}/output
  python3 ${SCRIPT_DIR}/scripts/verify_result.py --out ${SCRIPT_DIR}/output --length 32768

EOF

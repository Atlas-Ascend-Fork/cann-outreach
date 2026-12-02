#!/usr/bin/env bash
# =============================================================================
# AddCustom 算子工程构建入口脚本
#
# 用法:
#   bash build.sh           NPU 模式（默认）：编译自定义算子包并安装到
#                           ${ASCEND_CUSTOM_OPP_PATH}/vendors/add_custom
#   bash build.sh cpu       CPU 调试模式：编译 Ascend C 直调模式可执行程序
#                           build_cpu/add_custom_cpu（无需 NPU 环境）
#   bash build.sh clean     清理全部编译产物（build/、build_cpu/）
#   bash build.sh help      显示帮助信息
#
# 可通过环境变量配置:
#   ASCEND_TOOLKIT_HOME     CANN 工具包安装路径（未设置时自动尝试 source set_env.sh）
#   ASCEND_CUSTOM_OPP_PATH  自定义算子包安装路径（默认 ${HOME}/Ascend/opp）
#   SOC_VERSION             目标芯片型号（默认 ascend910b，可改为 ascend910b1 等）
# =============================================================================
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build"
CPU_BUILD_DIR="${PROJECT_ROOT}/build_cpu"
MODE="${1:-npu}"

log() { echo "[build.sh] $*"; }

usage() {
    echo "用法: bash build.sh [npu|cpu|clean|help]"
    echo "  npu    编译自定义算子包并安装到 \${ASCEND_CUSTOM_OPP_PATH}/vendors/add_custom（默认）"
    echo "  cpu    编译 CPU 调试模式可执行程序 build_cpu/add_custom_cpu"
    echo "  clean  清理编译产物"
    echo "  help   显示本帮助"
}

# 尝试加载 CANN 环境（若尚未加载）
setup_env() {
    if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
        for env_file in \
            "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
            "${HOME}/Ascend/ascend-toolkit/set_env.sh"; do
            if [ -f "${env_file}" ]; then
                log "source ${env_file}"
                # shellcheck disable=SC1090
                source "${env_file}"
                break
            fi
        done
    fi
}

build_npu() {
    setup_env
    if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
        log "错误: 未找到 CANN 环境，请先安装 CANN 并执行: source <CANN安装路径>/ascend-toolkit/set_env.sh"
        exit 1
    fi
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-${HOME}/Ascend/opp}"
    export SOC_VERSION="${SOC_VERSION:-ascend910b}"
    log "ASCEND_TOOLKIT_HOME    = ${ASCEND_TOOLKIT_HOME}"
    log "ASCEND_CUSTOM_OPP_PATH = ${ASCEND_CUSTOM_OPP_PATH}"
    log "SOC_VERSION            = ${SOC_VERSION}"

    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake "${PROJECT_ROOT}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DASCENDC_CPU_MODE=OFF \
        -DASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME}" \
        -DASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH}" \
        -DSOC_VERSION="${SOC_VERSION}"
    make -j"$(nproc 2>/dev/null || echo 8)"

    log "构建完成，自定义算子包已安装到: ${ASCEND_CUSTOM_OPP_PATH}/vendors/add_custom"
    log "运行环境请导出: export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
}

build_cpu() {
    setup_env
    if [ -n "${ASCEND_TOOLKIT_HOME}" ]; then
        log "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}（使用其中的 Ascend C 头文件）"
    else
        log "提示: 未检测到 CANN 环境，将尝试使用系统路径中的 Ascend C 头文件"
    fi
    mkdir -p "${CPU_BUILD_DIR}"
    cd "${CPU_BUILD_DIR}"
    cmake "${PROJECT_ROOT}" \
        -DCMAKE_BUILD_TYPE=Debug \
        -DASCENDC_CPU_MODE=ON \
        ${ASCEND_TOOLKIT_HOME:+-DASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME}"}
    make -j"$(nproc 2>/dev/null || echo 8)"
    log "CPU 调试程序已生成: ${CPU_BUILD_DIR}/add_custom_cpu"
    log "一键验证示例: bash ${PROJECT_ROOT}/scripts/run_cpu_mode.sh"
}

clean() {
    rm -rf "${BUILD_DIR}" "${CPU_BUILD_DIR}"
    log "已清理编译产物: build/ build_cpu/"
}

case "${MODE}" in
    npu)
        build_npu
        ;;
    cpu)
        build_cpu
        ;;
    clean)
        clean
        ;;
    help | -h | --help)
        usage
        ;;
    *)
        log "错误: 未知参数 '${MODE}'"
        usage
        exit 1
        ;;
esac

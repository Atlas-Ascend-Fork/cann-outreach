#!/usr/bin/env bash
#===============================================================================
# AddCustom 算子工程编译脚本
#
# 用法:
#   ./build.sh                  # 默认: 源码发布(在线编译) + 二进制发布
#   ./build.sh source           # 源码发布: 不编译 kernel, 保留源码 *.cpp
#                               #   (支持算子在线编译、ATC 模型转换场景)
#   ./build.sh binary           # 二进制发布: 编译 kernel 生成 *.o
#                               #   (支持单算子API/PyTorch/动态网络直接调用)
#   ./build.sh clean            # 清理构建产物
#
# 环境变量(可选, 用于覆盖 CMakeLists.txt 中的 CACHE 默认值):
#   ASCEND_SOC_SERIES   构建目标 AI 处理器系列, 默认 Ascend910B
#                       (需与 op_host/add_custom.cpp 中 AddConfig 对应,
#                        取值参考产品形态说明表1; npu-smi info 查询的型号名
#                        与构建目标标识不是同一个值)
#   VENDOR_NAME         算子包厂商名, 默认 customize
#
# 示例:
#   ASCEND_SOC_SERIES=Ascend910B ./build.sh source
#   ./build.sh binary && ./build.sh deploy
#===============================================================================
set -euo pipefail

# ----------------------------- 参数配置 --------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 编译模式: all(源码+二进制, 默认) / source(仅源码, 在线编译) / binary(仅二进制)
MODE="all"
ACTION="build"
INSTALL_PATH=""

# 构建目标默认值(可用环境变量覆盖)
export ASCEND_SOC_SERIES="${ASCEND_SOC_SERIES:-Ascend910B}"
export VENDOR_NAME="${VENDOR_NAME:-customize}"
PARALLEL_JOBS="$(nproc 2>/dev/null || echo 8)"

# ----------------------------- 日志函数 --------------------------------------
log()  { echo -e "\033[32m[build.sh]\033[0m $*"; }
warn() { echo -e "\033[33m[build.sh] WARNING:\033[0m $*"; }
die()  { echo -e "\033[31m[build.sh] ERROR:\033[0m $*" >&2; exit 1; }

# ----------------------------- 环境检查 --------------------------------------
check_env() {
    command -v cmake >/dev/null 2>&1 || die "未找到 cmake, 请先安装 (要求 >= 3.19)"
    command -v make  >/dev/null 2>&1 || die "未找到 make"
    command -v g++   >/dev/null 2>&1 || die "未找到 g++ (要求 >= 7.5)"

    # 加载 CANN 环境变量(若尚未加载)
    if [ -z "${ASCEND_HOME_PATH:-}" ]; then
        if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
            log "自动加载 CANN 环境变量: /usr/local/Ascend/ascend-toolkit/set_env.sh"
            source /usr/local/Ascend/ascend-toolkit/set_env.sh
        elif [ -f "/usr/local/Ascend/cann/set_env.sh" ]; then
            log "自动加载 CANN 环境变量: /usr/local/Ascend/cann/set_env.sh"
            source /usr/local/Ascend/cann/set_env.sh
        else
            die "未检测到 CANN 环境变量, 请先执行: source <CANN安装路径>/set_env.sh"
        fi
    fi
    log "CANN 环境: ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
}

# ----------------------------- 构建模式解析 ----------------------------------
# source 模式只保留源码(在线编译); binary 模式只保留二进制; all 两者都打包
cmake_mode_args() {
    case "${MODE}" in
        source)  echo "-DENABLE_SOURCE_PACKAGE=True -DENABLE_BINARY_PACKAGE=False" ;;
        binary)  echo "-DENABLE_SOURCE_PACKAGE=False -DENABLE_BINARY_PACKAGE=True" ;;
        all)     echo "-DENABLE_SOURCE_PACKAGE=True -DENABLE_BINARY_PACKAGE=True" ;;
        *)       die "未知编译模式: ${MODE} (可选: all / source / binary / clean)" ;;
    esac
}

# ----------------------------- 构建流程 --------------------------------------
do_build() {
    log "开始编译 AddCustom 算子工程"
    log "编译模式: ${MODE} | 构建目标: ${ASCEND_SOC_SERIES} | 厂商: ${VENDOR_NAME}"

    case "${MODE}" in
        source)  warn "源码发布模式: kernel 不预编译, 运行时在线编译 (支持入图/ATC 场景)" ;;
        binary)  log  "二进制发布模式: kernel 编译为 .o, 可直接调用 (aclnn/PyTorch 场景)" ;;
        all)     log  "完整发布模式: 源码 + 二进制均打包 (兼容所有调用场景)" ;;
    esac

    # 构建目标变化时需使用全新构建目录, 避免 CMakeCache 残留冲突
    rm -rf "${BUILD_DIR}"

    local mode_args
    mode_args="$(cmake_mode_args)"

    # shellcheck disable=SC2086
    cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
        -DASCEND_SOC_SERIES="${ASCEND_SOC_SERIES}" \
        -Dvendor_name="${VENDOR_NAME}" \
        ${mode_args}

    cmake --build "${BUILD_DIR}" --target binary package --parallel "${PARALLEL_JOBS}"

    # 定位生成的 run 包
    local run_pkg
    run_pkg="$(find "${BUILD_DIR}" -maxdepth 2 -name 'custom_opp_*.run' -type f | sort | head -n 1)"
    [ -n "${run_pkg}" ] || die "未找到算子安装包 custom_opp_*.run, 请检查编译日志"

    log "编译打包成功: ${run_pkg}"
    log "如需部署到 CANN, 请执行: ${run_pkg} 或 ./build.sh deploy"
}

# ----------------------------- 部署流程 --------------------------------------
do_deploy() {
    local run_pkg
    run_pkg="$(find "${BUILD_DIR}" -maxdepth 2 -name 'custom_opp_*.run' -type f | sort | head -n 1)"
    [ -n "${run_pkg}" ] || die "未找到算子安装包 custom_opp_*.run, 请先执行: ./build.sh"

    if [ -n "${INSTALL_PATH}" ]; then
        log "部署算子包到: ${INSTALL_PATH}"
        "${run_pkg}" --install-path="${INSTALL_PATH}"
    else
        log "部署算子包(默认路径 \$ASCEND_OPP_PATH)"
        "${run_pkg}"
    fi

    log "部署完成。请确认算子已安装:"
    log "  ls \$ASCEND_OPP_PATH/vendors/${VENDOR_NAME}/"
    log "后续调用需设置: export LD_LIBRARY_PATH=\$ASCEND_OPP_PATH/vendors/${VENDOR_NAME}/op_api/lib/:\$LD_LIBRARY_PATH"
}

# ----------------------------- 清理流程 --------------------------------------
do_clean() {
    log "清理构建产物: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
    log "清理完成"
}

# ----------------------------- 入口 ------------------------------------------
usage() {
    grep '^#' "$0" | sed -n '2,20p' | sed 's/^# \{0,1\}//'
}

[ $# -ge 1 ] || die "缺少参数。用法: ./build.sh [all|source|binary|clean|deploy] [deploy安装路径(可选)]"
ACTION="$1"
[ $# -ge 2 ] && INSTALL_PATH="$2"

case "${ACTION}" in
    all|source|binary)
        MODE="${ACTION}"
        check_env
        do_build
        ;;
    clean)
        do_clean
        ;;
    deploy)
        check_env
        do_deploy
        ;;
    usage|-h|--help)
        usage
        ;;
    *)
        usage
        die "未知动作: ${ACTION} (可选: all / source / binary / clean / deploy)"
        ;;
esac

log "done."

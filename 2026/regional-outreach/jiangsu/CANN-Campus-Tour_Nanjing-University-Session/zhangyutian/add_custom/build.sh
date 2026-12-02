#!/usr/bin/env bash
# ============================================================
#  add_custom 算子一键编译脚本
#
#  用法:
#    ./scripts/build.sh              # 定位 CANN → 加载环境 → 配置 → 编译
#    ./scripts/build.sh --clean      # 删除 build 目录后全新构建
#    ./scripts/build.sh --test       # 构建完成后运行 ctest
#    ./scripts/build.sh -j 16        # 指定编译并行度（默认: CPU 核数）
#    ./scripts/build.sh -h           # 显示帮助
#
#  CANN 路径解析优先级:
#    1. 环境变量 ASCEND_INSTALL_PATH
#    2. 常见默认安装路径（Linux / Windows Git Bash）
# ============================================================
set -euo pipefail

# ---------- 输出工具 ----------
if [[ -t 1 ]]; then
    C_INFO=$'\033[0;34m'; C_OK=$'\033[0;32m'; C_WARN=$'\033[0;33m'; C_ERR=$'\033[0;31m'; C_RST=$'\033[0m'
else
    C_INFO=""; C_OK=""; C_WARN=""; C_ERR=""; C_RST=""
fi
info() { printf '%s\n' "${C_INFO}[INFO]${C_RST} $*"; }
ok()   { printf '%s\n' "${C_OK}[ OK ]${C_RST} $*"; }
warn() { printf '%s\n' "${C_WARN}[WARN]${C_RST} $*"; }
fail() { printf '%s\n' "${C_ERR}[FAIL]${C_RST} $*"; exit 1; }

trap 'echo "" >&2; echo "构建失败（第 ${LINENO} 行），请检查上方错误信息。" >&2' ERR

usage() {
    cat <<'EOF'
add_custom 算子一键编译脚本

用法:
  ./scripts/build.sh              定位 CANN → 加载环境 → 配置 → 编译
  ./scripts/build.sh --clean      删除 build 目录后全新构建
  ./scripts/build.sh --test       构建完成后运行 ctest
  ./scripts/build.sh -j 16        指定编译并行度（默认: CPU 核数）
  ./scripts/build.sh -h           显示本帮助

CANN 路径解析优先级:
  1. 环境变量 ASCEND_INSTALL_PATH
  2. 常见默认安装路径（Linux: /usr/local/Ascend/... ；Windows Git Bash: /d/Ascend/...）
EOF
    exit 0
}

# ---------- 参数解析 ----------
CLEAN=0
RUN_TEST=0
JOBS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean) CLEAN=1 ;;
        --test)  RUN_TEST=1 ;;
        -j)
            [[ $# -ge 2 ]] || fail "-j 需要指定并行度，如 -j 16"
            JOBS="$2"; shift ;;
        -h|--help) usage ;;
        *) fail "未知参数: $1（-h 查看帮助）" ;;
    esac
    shift
done

# 脚本位于 scripts/ 下，项目根目录为其上一级
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT_DIR"

# ---------- 1. 定位 CANN 安装路径 ----------
CANN_PATH="${ASCEND_INSTALL_PATH:-}"
if [[ -z "$CANN_PATH" ]]; then
    for p in \
        "${HOME}/Ascend/ascend-toolkit/latest" \
        /usr/local/Ascend/ascend-toolkit/latest \
        /usr/local/Ascend/ascend-toolkit/8.* \
        /usr/local/Ascend/cann-*/latest \
        "${HOME}/Ascend/cann-*/latest" \
        /d/Ascend/ascend-toolkit/latest \
        /c/Ascend/ascend-toolkit/latest
    do
        if [[ -d "$p" ]]; then
            CANN_PATH="$p"
            break
        fi
    done
fi
[[ -n "$CANN_PATH" && -d "$CANN_PATH" ]] || \
    fail "未找到 CANN 安装路径。请先设置环境变量后重试，例如:
  export ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest"
ok "CANN 安装路径: ${CANN_PATH}"

# ---------- 2. 加载 CANN 环境 ----------
for f in "${CANN_PATH}/bin/setenv.bash" "${CANN_PATH}/set_env.bash"; do
    if [[ -f "$f" ]]; then
        # setenv.bash 为第三方脚本，临时关闭 -e/-u 防止其内部中断本脚本
        set +eu
        source "$f"
        rc=$?
        set -eu
        if [[ $rc -ne 0 ]]; then
            warn "setenv.bash 退出码非 0 (rc=${rc})，继续尝试构建..."
        else
            ok "已加载 CANN 环境: $f"
        fi
        break
    fi
done

# ---------- 3. 依赖检查 ----------
command -v cmake >/dev/null 2>&1 || fail "未找到 cmake，请先安装 cmake (>= 3.13)"
ok "cmake: $(cmake --version | head -n 1)"

# ---------- 4. 配置并编译 ----------
BUILD_DIR="${ROOT_DIR}/build"
if [[ $CLEAN -eq 1 && -d "$BUILD_DIR" ]]; then
    info "清理旧构建目录: $BUILD_DIR"
    rm -rf "$BUILD_DIR"
fi

info "CMake 配置..."
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_INSTALL_PATH="$CANN_PATH"

if [[ -z "$JOBS" ]]; then
    JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

info "开始编译 (-j${JOBS})..."
cmake --build "$BUILD_DIR" -j "$JOBS"

ok "构建完成！"
echo ""
echo "产物:"
echo "  Host Tiling 库: ${BUILD_DIR}/host_lib/libadd_custom_tiling.so"
echo "  设备核: 生产流程由 ATC / 算子开发工具链依据 op_graph/add_custom.json 编译"

# ---------- 5. 可选: 运行测试 ----------
if [[ $RUN_TEST -eq 1 ]]; then
    echo ""
    info "运行 ctest ..."
    ctest --test-dir "$BUILD_DIR" --output-on-failure
fi

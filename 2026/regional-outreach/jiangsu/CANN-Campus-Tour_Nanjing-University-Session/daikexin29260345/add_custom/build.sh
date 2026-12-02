# ============================================================================
# 构建入口 - add_custom Ascend C 算子 (float16, 2D ND, Kernel 直调)
# ============================================================================
#
# 用法：
#   bash build.sh           # 设置 CANN 环境 → CMake 配置 → 编译
#   bash build.sh --clean   # 清空 build/ 后重新构建
#
# 退出码：
#   0  构建成功
#   1  构建失败
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 算子二进制名称
OP_NAME="add_custom"

CLEAN=0
for arg in "$@"; do
    case "$arg" in
        --clean) CLEAN=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/3] 设置 CANN 环境 ==="
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    die "ASCEND_HOME_PATH 未设置，请先配置 CANN 环境，例如: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

echo "=== [2/3] CMake 配置 ==="
if [ "${CLEAN}" -eq 1 ]; then
    rm -rf build
fi
mkdir -p build
cd build
cmake .. || die "cmake 配置失败"

echo "=== [3/3] 编译 ==="
make -j4 || die "make 编译失败"
cd ..

echo "=== 构建成功 ==="
echo "  可执行文件: ${SCRIPT_DIR}/build/${OP_NAME}"
echo ""
echo "后续验证步骤（在 build/ 目录下执行）:"
echo "  python3 ../scripts/gen_data.py"
echo "  ./${OP_NAME}"
echo "  python3 ../scripts/verify_result.py output/output.bin output/golden.bin"

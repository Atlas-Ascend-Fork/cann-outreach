#!/usr/bin/env bash
# ============================================================================
# add_custom 一键脚本：编译 -> 生成测试数据 -> 运行 kernel -> 精度验证
#
# 前置条件：Linux + CANN 已安装，且 ASCEND_HOME_PATH 已导出
#
# 用法：
#   bash run.sh              # 完整流程（含编译）
#   bash run.sh --skip-build # 跳过编译，复用已有产物
#
# 退出码：
#   0  全部步骤成功
#   1  某步骤失败（stderr 有具体说明）
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 算子可执行文件名称（与 CMakeLists.txt 中 add_executable 一致）
OP_NAME="add_custom"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/4] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先配置 CANN 环境"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_NAME}" ] || die "--skip-build 指定但 build/${OP_NAME} 不存在，请先完整编译"
    echo "=== [2/4] 跳过编译（复用已有产物） ==="
else
    echo "=== [2/4] 编译 ==="
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j4 || die "make 编译失败"
    cd ..
fi

echo "=== [3/4] 生成测试数据 ==="
cd build
python3 ../scripts/gen_data.py || die "gen_data.py 执行失败"

echo "=== [4/4] 运行 kernel ==="
rm -f output/output.bin
"./${OP_NAME}" || die "Kernel 运行失败"
[ -f output/output.bin ] || die "Kernel 运行后 output.bin 不存在（静默失败）"

echo "=== 精度验证 ==="
python3 ../scripts/verify_result.py output/output.bin output/golden.bin \
    || die "精度验证失败（verify_result.py 返回非零）"

echo "=== 完成 ==="
exit 0

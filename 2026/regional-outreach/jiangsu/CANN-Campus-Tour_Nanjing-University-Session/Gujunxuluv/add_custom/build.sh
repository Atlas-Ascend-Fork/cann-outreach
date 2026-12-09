#!/bin/bash
# ============================================================================
# add_custom 算子工程编译入口脚本
#
# 依赖：
#   - CANN 8.5.0+（算子工程编译拓展模式，find_package + npu_op_* 接口）
#   - CMake >= 3.16（使用 CMakePresets.json 需 >= 3.19）
#
# 用法：
#   ./build.sh           # 编译并生成算子 run 包（build_out/）
#   ./build.sh clean     # 清理编译产物
#
# 可选环境变量：
#   ASCEND_CANN_PACKAGE_PATH  CANN 软件包路径（默认依次取 ASCEND_HOME_PATH、
#                             /usr/local/Ascend/cann）
#   ASCEND_COMPUTE_UNIT       目标芯片型号（默认 ascend910b，
#                             可用 npu-smi info 查询 Name 字段）
# ============================================================================
set -e
script_path=$(cd "$(dirname "$0")" && pwd)
cd "$script_path"

# ---------- 0. 清理 ----------
if [ "$1" == "clean" ]; then
    rm -rf "$script_path/build_out"
    echo "[INFO] 已清理 $script_path/build_out"
    exit 0
fi

# ---------- 1. 检测 CANN 路径（优先级：ASCEND_CANN_PACKAGE_PATH > ASCEND_HOME_PATH > 默认值） ----------
if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    if [ -n "$ASCEND_HOME_PATH" ] && [ -d "$ASCEND_HOME_PATH" ]; then
        ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
    else
        ASCEND_CANN_PACKAGE_PATH="/usr/local/Ascend/cann"
    fi
fi
if [ ! -d "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "[ERROR] CANN 路径不存在: $ASCEND_CANN_PACKAGE_PATH"
    echo "[ERROR] 请先执行 source <CANN路径>/set_env.sh，或显式设置 ASCEND_CANN_PACKAGE_PATH"
    exit 1
fi
echo "[INFO] CANN 路径: $ASCEND_CANN_PACKAGE_PATH"

SOC_NAME=${ASCEND_COMPUTE_UNIT:-ascend910b}
echo "[INFO] 目标芯片: $SOC_NAME"

BUILD_DIR="$script_path/build_out"
mkdir -p "$BUILD_DIR"

# ---------- 2. cmake 配置（>= 3.19 使用 preset，否则显式传参） ----------
cmake_version=$(cmake --version | head -n1 | awk '{print $3}')
if awk -v a="$cmake_version" -v b="3.19.0" 'BEGIN{exit !(a+0 < b+0)}'; then
    echo "[INFO] cmake $cmake_version < 3.19，使用显式参数配置"
    cmake -S "$script_path" -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH" \
        -DASCEND_COMPUTE_UNIT="$SOC_NAME" \
        -Dvendor_name=customize
else
    echo "[INFO] cmake $cmake_version，使用 CMakePresets default 预设"
    cmake -S "$script_path" -B "$BUILD_DIR" --preset=default \
        -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH" \
        -DASCEND_COMPUTE_UNIT="$SOC_NAME"
fi

# ---------- 3. 编译 binary + 生成 run 包 ----------
cmake --build "$BUILD_DIR" --target binary -j"$(nproc)"
cmake --build "$BUILD_DIR" --target package -j"$(nproc)"

echo "[INFO] 编译完成，算子 run 包位于: $BUILD_DIR"
ls -l "$BUILD_DIR"/*.run 2>/dev/null || true
echo "[INFO] 部署: bash scripts/deploy.sh [install_path]（或直接执行 ./build_out/custom_opp_*.run）"

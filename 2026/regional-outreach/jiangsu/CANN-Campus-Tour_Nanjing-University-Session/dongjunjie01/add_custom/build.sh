#!/bin/bash
#
# AddCustom 算子工程编译入口脚本
#
# 使用方法：
#   ./build.sh [soc_version] [build_type]
#
# 参数说明：
#   soc_version   目标昇腾 AI 处理器型号（如 ascend910b、ascend310p），默认 ascendxxx
#   build_type    构建类型（Release/Debug），默认 Release
#
# 示例：
#   ./build.sh                    # 使用默认配置编译
#   ./build.sh ascend910b         # 编译指定型号
#   ./build.sh ascend910b Debug   # 编译 Debug 版本
#
# 编译产物：
#   build/custom_opp_*.run        # 算子安装包（可执行 ./build/custom_opp_*.run 安装）
#
# 环境要求：
#   1. 已安装 CANN 开发环境（Ascend-cann-toolkit）
#   2. 已设置环境变量：source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   3. CMake >= 3.16
#   4. 已安装 cmake 与 make

set -e

# 解析参数
SOC_VERSION="${1:-ascendxxx}"
BUILD_TYPE="${2:-Release}"

# 工程根目录（脚本所在目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================"
echo "AddCustom Operator Build Script"
echo "========================================"
echo "Project root:    $SCRIPT_DIR"
echo "SOC version:     $SOC_VERSION"
echo "Build type:     $BUILD_TYPE"
echo "========================================"

# 检查 CANN 环境变量
if [ -z "$ASCEND_TOOLKIT_HOME" ]; then
    echo "Warning: ASCEND_TOOLKIT_HOME not set."
    echo "Please source the CANN toolkit environment script first:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

# 创建构建目录
BUILD_DIR="$SCRIPT_DIR/build"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# 配置 CMake
echo "[1/2] Configuring CMake..."
cmake -S "$SCRIPT_DIR" \
      -B "$BUILD_DIR" \
      -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
      -DASCEND_SOC_SERIES="$SOC_VERSION" \
      -DCMAKE_INSTALL_PREFIX="$BUILD_DIR"

# 编译并打包
echo "[2/2] Building and packaging..."
cmake --build "$BUILD_DIR" --target binary package --parallel 8

echo "========================================"
echo "Build completed successfully!"
echo "========================================"
echo "Output package: $BUILD_DIR/custom_opp_*.run"
echo ""
echo "To install the operator package, run:"
echo "  ./build/custom_opp_*.run"
echo ""
echo "After installation, set LD_LIBRARY_PATH:"
echo "  export LD_LIBRARY_PATH=/usr/local/Ascend/announcements/op_api/lib/:\$LD_LIBRARY_PATH"
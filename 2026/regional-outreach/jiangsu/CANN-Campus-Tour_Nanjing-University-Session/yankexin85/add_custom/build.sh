#!/bin/bash
# add_custom 算子构建入口
# 用法: bash build.sh [CANN包路径]
# 默认从环境变量或 /usr/local/Ascend/ascend-toolkit/latest 获取 CANN 包路径
set -e

BUILD_DIR=build
CANN_PATH="${1:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"

if [ ! -d "$CANN_PATH" ]; then
    echo "[ERROR] 未找到 CANN 软件包: $CANN_PATH"
    echo "        请传入路径: bash build.sh /path/to/ascend-toolkit/latest"
    exit 1
fi

echo "[INFO] CANN 路径: $CANN_PATH"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# 1) Host 侧 tiling 库
cmake -B "$BUILD_DIR" -S . \
      -DASCEND_CANN_PACKAGE_PATH="$CANN_PATH" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j8

# 2) Kernel 侧：使用 CANN 自带的 Ascend C 算子编译方式
#    （若环境提供 msopgen/msopst 工程模板，可将 op_kernel 加入其编译流程）
echo "[INFO] Host 侧构建完成，产物: $BUILD_DIR/libcust_optiling.so"
echo "[INFO] 如需打包安装，请参考 README.md 中的编译与部署说明"

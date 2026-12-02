#!/bin/bash
# =============================================================================
# add_custom 算子构建入口脚本
#
# 用法:
#   bash build.sh          # 完整构建（生成 opcfg + opc 编译算子包 + CMake 构建 Tiling 库）
#   bash build.sh clean    # 清理构建产物
#
# 依赖:
#   - CANN 已安装，且已执行 source <CANN安装目录>/ascend-toolkit/set_env.sh
#     （或通过环境变量 ASCEND_HOME_PATH 指定 CANN 安装目录）
#   - python3、cmake(>=3.13)、gcc
# =============================================================================
set -e

BUILD_PATH="./build"
OPCFG_PATH="./scripts/opcfg.json"
OPDEF_PATH="./op_host/add_custom.json"

# -----------------------------------------------------------------------------
# 清理构建产物
# -----------------------------------------------------------------------------
if [ "$1" == "clean" ]; then
    rm -rf "${BUILD_PATH}" "${OPCFG_PATH}"
    echo "clean done"
    exit 0
fi

# -----------------------------------------------------------------------------
# 1. 加载 Ascend 环境（如已加载过 set_env.sh 可跳过，此处按默认路径处理）
# -----------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend"
fi
if [ -f "${ASCEND_HOME_PATH}/ascend-toolkit/set_env.sh" ]; then
    source "${ASCEND_HOME_PATH}/ascend-toolkit/set_env.sh"
else
    echo "警告: 未找到 ${ASCEND_HOME_PATH}/ascend-toolkit/set_env.sh，" \
         "请确认 CANN 安装路径（可通过 ASCEND_HOME_PATH 环境变量指定）"
fi

# -----------------------------------------------------------------------------
# 2. 生成 opcfg.json（opc 编译所需的算子配置）
# -----------------------------------------------------------------------------
python3 ./scripts/gen_opcfg.py "${OPDEF_PATH}" "${OPCFG_PATH}"

# -----------------------------------------------------------------------------
# 3. opc 编译算子包
#    产物输出到 build/output/ 下（含 Host 侧动态库、Tiling 库与 Kernel 二进制）
# -----------------------------------------------------------------------------
opc --version=asc \
    --build_path="${BUILD_PATH}/output" \
    --opcfg="${OPCFG_PATH}" \
    --opdef="${OPDEF_PATH}" \
    --source_dir=./op_host \
    --source_dir=./op_kernel

# -----------------------------------------------------------------------------
# 4. （可选）CMake 构建 Host 侧 Tiling 共享库，便于 CPU 侧验证 Tiling 逻辑
# -----------------------------------------------------------------------------
if command -v cmake > /dev/null 2>&1; then
    mkdir -p "${BUILD_PATH}/cmake"
    (cd "${BUILD_PATH}/cmake" && cmake ../../ -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)")
else
    echo "提示: 未检测到 cmake，跳过 Tiling 库构建（不影响算子包编译）"
fi

echo "================ build success ================"
echo "算子包输出目录: ${BUILD_PATH}/output"

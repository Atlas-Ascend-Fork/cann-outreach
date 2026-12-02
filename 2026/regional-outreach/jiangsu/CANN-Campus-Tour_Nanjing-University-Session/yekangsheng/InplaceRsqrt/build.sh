#!/bin/bash
# ============================================================
# InplaceRsqrt 算子编译脚本
# 用法:  bash build.sh [SOC_VERSION]
#   SOC_VERSION 可选: ascend910b / ascend310b / ascend910 等
# 产物:  build_out/libinplace_rsqrt.so (host)
#        build_out/inplace_rsqrt.o   (kernel)
# ============================================================
set -e

cur_path=$(cd "$(dirname "$0")"; pwd)
SOC_VERSION=${1:-ascend910b}

# ---------- 1. 检查并设置 CANN 环境 ----------
if [ -z "$ASCEND_HOME_PATH" ]; then
    for p in /usr/local/Ascend/ascend-toolkit/latest "$HOME/Ascend/ascend-toolkit/latest"; do
        if [ -d "$p" ]; then
            export ASCEND_HOME_PATH="$p"
            break
        fi
    done
fi
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] 未找到 CANN 开发包，请先执行: source ${CANN安装目录}/set_env.sh"
    exit 1
fi
if [ -f "$ASCEND_HOME_PATH/bin/setenv.bash" ]; then
    source "$ASCEND_HOME_PATH/bin/setenv.bash"
fi
echo "[INFO] CANN  路径 : $ASCEND_HOME_PATH"
echo "[INFO] 芯片型号   : $SOC_VERSION"

# ---------- 2. CMake 编译 ----------
build_dir="$cur_path/build_out"
rm -rf "$build_dir"
mkdir -p "$build_dir"

cmake -B "$build_dir" -S "$cur_path" \
      -DCMAKE_BUILD_TYPE=Release \
      -DSOC_VERSION="$SOC_VERSION"
cmake --build "$build_dir" -j8

echo ""
echo "[INFO] 编译完成，产物位于: $build_dir"
echo "        - host  算子库 : $build_dir/libinplace_rsqrt.so"
echo "        - kernel 产物  : $build_dir/op_kernel/inplace_rsqrt.o"

#!/bin/bash
# add_custom —— 编译 Host 侧单元测试 (ut_add_custom)
#
# 前置条件：
#   1. 已加载 CANN 环境（本脚本会自动 source setenv.bash / set_env.sh）
#   2. 已执行 build.sh 完成算子编译安装，
#      生成了单算子 API 头文件 aclnn_add_custom.h 与动态库 libcust_opapi.so
#
# 用法：
#   ./build_ut.sh [aclnn_add_custom.h 所在目录] [libcust_opapi.so 所在目录]
#   不带参数时自动在 build_out/ 与 $ASCEND_HOME_PATH/opp/ 下搜索。
#
# 产物：scripts/ut_add_custom（可执行文件）

set -e

# ---- 1. 加载 CANN 环境 ----
ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
if [ -f "$ASCEND_HOME_PATH/bin/setenv.bash" ]; then
    # shellcheck disable=SC1091
    source "$ASCEND_HOME_PATH/bin/setenv.bash"
elif [ -f "$ASCEND_HOME_PATH/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$ASCEND_HOME_PATH/set_env.sh"
else
    echo "[ERROR] 未找到 $ASCEND_HOME_PATH 下的 setenv.bash / set_env.sh，请先安装并配置 CANN 环境"
    exit 1
fi
echo "[INFO] using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(dirname "$SCRIPT_DIR")
CANN_LIB="$ASCEND_HOME_PATH/lib64"

# ---- 2. 定位单算子 API 头文件目录与库目录 ----
INC_DIR=${1:-}
LIB_DIR=${2:-}

if [ -z "$INC_DIR" ]; then
    found=$(find "$PROJECT_DIR/build_out" -maxdepth 4 -name aclnn_add_custom.h 2>/dev/null | head -1)
    [ -z "$found" ] && found=$(find "$ASCEND_HOME_PATH/opp" -maxdepth 6 -name aclnn_add_custom.h 2>/dev/null | head -1)
    [ -n "$found" ] && INC_DIR=$(dirname "$found")
fi
if [ -z "$LIB_DIR" ]; then
    found=$(find "$PROJECT_DIR/build_out" -maxdepth 4 -name "libcust_opapi.so" 2>/dev/null | head -1)
    [ -z "$found" ] && found=$(find "$ASCEND_HOME_PATH/opp" -maxdepth 6 -name "libcust_opapi.so" 2>/dev/null | head -1)
    [ -n "$found" ] && LIB_DIR=$(dirname "$found")
fi

if [ -z "$INC_DIR" ] || [ ! -f "$INC_DIR/aclnn_add_custom.h" ]; then
    echo "[ERROR] 未找到 aclnn_add_custom.h。请先执行 ./build.sh 编译安装算子，"
    echo "        或手动指定头文件目录: ./build_ut.sh <include目录> <lib目录>"
    exit 1
fi
if [ -z "$LIB_DIR" ] || [ ! -f "$LIB_DIR/libcust_opapi.so" ]; then
    echo "[ERROR] 未找到 libcust_opapi.so。请先执行 ./build.sh 编译安装算子，"
    echo "        或手动指定库目录: ./build_ut.sh <include目录> <lib目录>"
    exit 1
fi
echo "[INFO] opapi include: $INC_DIR"
echo "[INFO] opapi lib    : $LIB_DIR"

# ---- 3. 选择 aclnn 总库（libopapi.so 为总库；不同版本可能只有分类库）----
OPAPI_LIB=""
for cand in "$CANN_LIB/libopapi.so" "$CANN_LIB/libopapi_nn.so" "$CANN_LIB/libopapi_math.so"; do
    if [ -f "$cand" ]; then
        OPAPI_LIB="$cand"
        break
    fi
done
if [ -z "$OPAPI_LIB" ]; then
    echo "[ERROR] 未在 $CANN_LIB 找到 libopapi*.so，请检查 CANN 安装"
    exit 1
fi
echo "[INFO] opapi lib    : $OPAPI_LIB"

# ---- 4. 编译 ----
OUT_BIN="$SCRIPT_DIR/ut_add_custom"
g++ -O2 -std=c++14 -o "$OUT_BIN" "$SCRIPT_DIR/ut_add_custom.cpp" \
    -I"$ASCEND_HOME_PATH/include" \
    -I"$ASCEND_HOME_PATH/include/aclnn" \
    -I"$INC_DIR" \
    -L"$LIB_DIR" \
    -lcust_opapi \
    "$CANN_LIB/libascendcl.so" \
    "$CANN_LIB/libnnopbase.so" \
    "$OPAPI_LIB" \
    -Wl,-rpath,"$LIB_DIR" \
    -Wl,-rpath,"$CANN_LIB"

echo "[INFO] build ok: $OUT_BIN"
echo "[INFO] 运行方式: cd $PROJECT_DIR && python3 scripts/gen_data.py data --shape 4,1024 && $OUT_BIN data --shape 4,1024"

#!/bin/bash
# add_custom 自定义算子工程编译入口脚本（CANN 8.0 自定义算子工程）
# 用法：在本工程根目录执行  bash build.sh
# 说明：本脚本为 CANN 8.0 算子工程 build.sh 的模板；msopgen gen 会按 CANN 版本生成精确版本。
#       依赖 CANN 内部 cmake/ 目录（config.cmake / func.cmake / intf.cmake / makeself.cmake / util/），
#       该目录由 msopgen gen 生成（见 README「构建流程」第 1 步）。
set -e

script_path=$(cd "$(dirname "$0")" && pwd)
build_dir=${script_path}/build_out

# 解析 CANN 安装路径（优先级：ASCEND_HOME_PATH > BASE_LIBS_PATH 的上级目录 > ASCEND_AICPU_PATH）
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -n "$BASE_LIBS_PATH" ]; then
        ASCEND_HOME_PATH=$(dirname "$BASE_LIBS_PATH")
    elif [ -n "$ASCEND_AICPU_PATH" ]; then
        ASCEND_HOME_PATH="$ASCEND_AICPU_PATH"
    fi
fi
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "ERROR: ASCEND_HOME_PATH 未设置，请先 source CANN 的 set_env.sh" >&2
    exit 1
fi
export ASCEND_HOME_PATH
echo "[build] ASCEND_HOME_PATH=$ASCEND_HOME_PATH"

# 清理旧产物
rm -rf "$build_dir"

# 解析 CMakePresets.json（CANN 提供的 preset_parse.py；不存在时退回直接读 preset）
PYS=$(command -v python3 || command -v python)
opts=""
preset_parse="$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/preset_parse.py"
if [ -f "$preset_parse" ]; then
    opts=$("$PYS" "$preset_parse" "$script_path/CMakePresets.json")
fi

# CMake >= 3.19 使用 --preset=default；CANN 8.0 要求 CMake >= 3.19
cmake_ver=$(cmake --version | grep "cmake version" | awk '{print $3}')
if [ "$(printf '%s\n' "3.19.0" "$cmake_ver" | sort -V | head -n1)" = "3.19.0" ]; then
    cmake -S "$script_path" -B "$build_dir" --preset=default $opts
else
    echo "[build] WARNING: CMake < 3.19，退回 -D 传参（建议使用 CMake >= 3.19）" >&2
    cmake -S "$script_path" -B "$build_dir" $opts
fi

cmake --build "$build_dir" -j

echo "[build] 完成，产物："
ls -l "$build_dir"/custom_opp_*.run 2>/dev/null || echo "  （未找到 .run，请检查上方报错）"

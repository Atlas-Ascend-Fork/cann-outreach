# CMakeLists.txt — inplace_rsqrt 原位算子
#
# Ascend C kernel 须由 ccec 编译器编译，此处通过自定义目标
# 调用 build.sh（内部执行 scripts/build_kernel.sh）完成编译。
#
# 用法：
#   cmake -B build -S .
#   cmake --build build
#
cmake_minimum_required(VERSION 3.13)
project(inplace_rsqrt_ascendc NONE)

add_custom_target(inplace_rsqrt_kernel ALL
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/build.sh
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Building inplace_rsqrt kernel with ccec..."
    VERBATIM
)

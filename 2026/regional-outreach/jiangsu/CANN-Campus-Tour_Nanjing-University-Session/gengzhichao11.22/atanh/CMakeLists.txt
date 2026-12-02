# AscendC 自定义算子通用构建脚本示例
cmake_minimum_required(VERSION 3.16)
project(atanh_custom)

set(CMAKE_CXX_STANDARD 17)

# 建议通过 MindStudio / msopgen 生成的工程构建；此处提供 hand-made 的编译入口
# 使用示例（需先 source CANN 环境）:
#   bash build.sh

set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
if(NOT CANN_ROOT)
    message(FATAL_ERROR "请先 source CANN 环境变量, 如 set_env.bash")
endif()

include_directories(
    ${CANN_ROOT}/include
    ${CANN_ROOT}/include/runtime
    ${CANN_ROOT}/include/tiling
    ${CANN_ROOT}/include/graph
    ${CANN_ROOT}/include/register
    ${CANN_ROOT}/include/ascendc
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(atanh_custom_host SHARED ${HOST_SRC})
target_compile_definitions(atanh_custom_host PRIVATE)
target_link_libraries(atanh_custom_host PRIVATE
    ascendcl
    graph
    register
    tiling
    c_sec
)

# kernel 侧使用 AscendC 编译流程（bisheng / aic 编译），通常由 CANN 的
# kernel 编译脚本封装，这里仅提示目标：
#   编译目标: atanh_custom (kernel, aic)
#   输入: op_kernel/atanh_custom.cpp

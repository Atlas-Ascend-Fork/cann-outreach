# add_custom 算子工程 CMakeLists.txt
cmake_minimum_required(VERSION 3.16)
project(add_custom)

if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B" CACHE STRING "SoC 型号，如 Ascend910B/Ascend310P")
endif()

# Host 侧算子实现（tiling、shape 推导、算子注册）
file(GLOB_RECURSE OP_HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# Kernel 侧算子实现（.cpp 将由 CANN 工具链处理为 .o）
file(GLOB_RECURSE OP_KERNEL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

add_library(add_custom_host SHARED ${OP_HOST_SOURCES})
target_compile_definitions(add_custom_host PRIVATE SOC_VERSION="${SOC_VERSION}")

# Kernel 侧交由 CANN 的 ai_core 工具链编译（在支持 CANN 环境下由 build.sh 驱动）
add_library(add_custom_kernel OBJECT ${OP_KERNEL_SOURCES})
target_compile_definitions(add_custom_kernel PRIVATE SOC_VERSION="${SOC_VERSION}")

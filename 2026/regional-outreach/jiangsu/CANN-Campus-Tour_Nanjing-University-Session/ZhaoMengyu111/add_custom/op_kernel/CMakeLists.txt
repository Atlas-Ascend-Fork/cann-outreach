# ============================================================
# op_kernel 子工程：独立构建 Kernel 侧库 libadd_custom_kernel
#
#   独立构建（在本目录下执行）：
#     mkdir -p build && cd build
#     cmake -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest ..
#     make
#
#   顶层聚合构建时本文件由 add_subdirectory(../op_kernel) 引入。
# ============================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom_kernel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 若独立构建，则在此处解析 CANN 路径；顶层构建时由父工程预先设置
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# Kernel 源码在 CPU 域（ASCENDC_CPU_DEBUG）下编译为宿主代码，
# NPU 实机部署时由算子包框架以 make target=... 方式编译。
add_library(add_custom_kernel STATIC add_custom.cpp)

target_include_directories(add_custom_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host
)

target_compile_definitions(add_custom_kernel PRIVATE ASCENDC_CPU_DEBUG)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(add_custom_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

cmake_minimum_required(VERSION 3.5.1)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# CANN 包路径（可用 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖）
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE STRING "CANN toolkit path")
endif()

# 目标芯片型号（可选：ascend910 / ascend910b / ascend310p 等）
if(NOT PRODUCT_TYPE)
    set(PRODUCT_TYPE "ascend910b" CACHE STRING "SoC type")
endif()

list(APPEND CMAKE_MODULE_PATH ${ASCEND_CANN_PACKAGE_PATH}/tools/cmake)
include(cmake/ascend.cmake)

file(GLOB HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# Host 侧算子库：注册 OpDef、InferShape、Tiling，编译生成 libadd_custom.so
add_library(add_custom SHARED ${HOST_SOURCES})
target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/runtime
)

# Kernel 侧：使用 CANN 提供的 ascendc 宏，把 kernel 编译为目标芯片的二进制
add_modules_style_compile()
ascendc_library(add_custom_kernels OBJ ${KERNEL_SOURCES})
ascendc_kernel_compile(add_custom_kernels)

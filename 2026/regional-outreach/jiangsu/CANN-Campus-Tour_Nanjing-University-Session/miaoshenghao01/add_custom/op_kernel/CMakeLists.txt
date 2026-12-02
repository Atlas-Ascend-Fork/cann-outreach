# Kernel 侧：调用 CANN 提供的 ascendc_library 编译 AICore Kernel
cmake_minimum_required(VERSION 3.16.0)
project(ops_kernel_src)

list(APPEND CMAKE_MODULE_PATH ${ASCEND_CANN_PACKAGE_PATH}/tools/cmake)

file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

ascendc_library(add_custom_kernels SHARED ${KERNEL_SRC})

# atanh 自定义算子构建脚本
# 依赖 CANN 开发环境（ASCEND_HOME_PATH 指向 CANN 安装目录）

cmake_minimum_required(VERSION 3.16)
project(atanh_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

set(CANN_DIR $ENV{ASCEND_HOME_PATH})

# Host 侧源文件
file(GLOB HOST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
# Kernel 侧源文件
file(GLOB KERNEL_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_library(atanh_host SHARED ${HOST_SRCS})
target_include_directories(atanh_host PRIVATE
    ${CANN_DIR}/include
    ${CANN_DIR}/include/graph
    ${CANN_DIR}/include/ge
    ${CANN_DIR}/include/tiling
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

add_library(atanh_kernel OBJECT ${KERNEL_SRCS})
target_include_directories(atanh_kernel PRIVATE
    ${CANN_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

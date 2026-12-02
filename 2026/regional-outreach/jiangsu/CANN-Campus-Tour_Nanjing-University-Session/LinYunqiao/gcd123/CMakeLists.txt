# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# gcd123 自定义算子 CMake 构建配置
#
# 说明:
#   1. op_host/ 下的算子定义与 tiling 源码编译为算子注册动态库 libgcd123.so
#   2. op_kernel/gcd123.cpp 使用 CANN 的 ccec 编译器编译为设备侧目标文件
#   3. package 目标将上述产物组装为可安装的自定义算子包 build/package/
#
# 常用命令:
#   cmake -B build -DSOC_VERSION=ascend910b
#   cmake --build build --target package

cmake_minimum_required(VERSION 3.13)
project(gcd123 CXX)

# ===================== 参数配置 =====================
# 目标芯片架构
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b" CACHE STRING "目标芯片架构, 如 ascend910b / ascend310b")
endif()

# CANN Toolkit 路径: 优先读取环境变量 ASCEND_HOME_PATH
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME_PATH $ENV{ASCEND_TOOLKIT_HOME})
else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

message(STATUS "SOC_VERSION      = ${SOC_VERSION}")
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(BUILD_OP_HOST_DIR   ${CMAKE_BINARY_DIR}/op_host)
set(BUILD_OP_KERNEL_DIR ${CMAKE_BINARY_DIR}/op_kernel)
set(PACKAGE_DIR         ${CMAKE_BINARY_DIR}/package)

# ===================== 1. op_host: 算子注册库 =====================
# Host 侧算子定义 + tiling 编译为注册动态库，运行时由图引擎进程加载，
# 注册符号在加载时由图引擎进程内解析，因此无需显式链接 CANN 库。
add_library(gcd123_register SHARED
    op_host/gcd123.cpp
    op_host/gcd123_tiling.cpp
)
target_include_directories(gcd123_register PRIVATE
    ${ASCEND_HOME_PATH}/include
    ${CMAKE_SOURCE_DIR}/op_host
)
set_target_properties(gcd123_register PROPERTIES
    OUTPUT_NAME gcd123
    LIBRARY_OUTPUT_DIRECTORY ${BUILD_OP_HOST_DIR}
)

# ===================== 2. op_kernel: ccec 编译 =====================
set(CCEC ${ASCEND_HOME_PATH}/tools/ccec_compiler/bin/ccec)
set(KERNEL_O ${BUILD_OP_KERNEL_DIR}/gcd123.o)

add_custom_command(
    OUTPUT ${KERNEL_O}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${BUILD_OP_KERNEL_DIR}
    COMMAND ${CCEC} --kernel -O2
            -I${CMAKE_SOURCE_DIR}/op_host
            -I${ASCEND_HOME_PATH}/include
            -o ${KERNEL_O}
            ${CMAKE_SOURCE_DIR}/op_kernel/gcd123.cpp
    DEPENDS ${CMAKE_SOURCE_DIR}/op_kernel/gcd123.cpp
            ${CMAKE_SOURCE_DIR}/op_host/gcd123_tiling.h
    COMMENT "ccec: compiling kernel gcd123"
)
add_custom_target(gcd123_kernel DEPENDS ${KERNEL_O})

# ===================== 3. package: 组装安装包 =====================
# 自定义算子标准布局:
#   package/op_host/libgcd123.so
#   package/op_kernel/gcd123.o
add_custom_command(
    OUTPUT ${PACKAGE_DIR}/.build_stamp
    COMMAND ${CMAKE_COMMAND} -E make_directory ${PACKAGE_DIR}/op_host
    COMMAND ${CMAKE_COMMAND} -E make_directory ${PACKAGE_DIR}/op_kernel
    COMMAND ${CMAKE_COMMAND} -E copy ${BUILD_OP_HOST_DIR}/libgcd123.so ${PACKAGE_DIR}/op_host/
    COMMAND ${CMAKE_COMMAND} -E copy ${KERNEL_O} ${PACKAGE_DIR}/op_kernel/
    COMMAND ${CMAKE_COMMAND} -E touch ${PACKAGE_DIR}/.build_stamp
    DEPENDS gcd123_register gcd123_kernel
    COMMENT "assembling custom op package -> ${PACKAGE_DIR}"
)
add_custom_target(package DEPENDS ${PACKAGE_DIR}/.build_stamp)

# 默认 all 目标：注册库 + kernel
add_custom_target(build_all ALL
    DEPENDS gcd123_register gcd123_kernel
)

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# add_custom 算子工程顶层构建配置
#
# 依赖：
#   - CMake >= 3.16
#   - gcc/g++（C++17）
#   - CANN 工具包（通过 ASCEND_HOME_PATH 指定安装路径）

cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

# CANN 安装路径（优先使用 -D 传入，其次读取环境变量）
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    endif()
endif()
if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    message(FATAL_ERROR "ASCEND_HOME_PATH 未设置，请先执行 CANN 的 set_env.sh 或通过 -DASCEND_HOME_PATH=<CANN安装路径> 指定")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# host 侧（opdef + tiling）与 kernel 侧
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CMake 构建配置 - Gcd123 Ascend C Kernel 直调工程
# ============================================================================
#
# 产物：build/gcd123
# 用法：先 source CANN 的 set_env.sh，再 cmake .. && make -j
#
# 说明：
#   - 目标 SoC 为 Ascend910B（Atlas A2），ASC 编译选项 --npu-arch=dav-2201；
#   - 仅构建直调可执行文件，不依赖 PyTorch / torch_npu，便于在纯 CANN 环境复现；
#   - ACL 头文件与库路径按宿主架构选择 aarch64-linux 或 x86_64-linux。
# ============================================================================

cmake_minimum_required(VERSION 3.16)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ENV{ASCEND_HOME_PATH} "$ENV{ASCEND_TOOLKIT_HOME}")
    else()
        message(FATAL_ERROR "ASCEND_HOME_PATH is not set. Please source ${ASCEND_HOME_PATH}/set_env.sh first.")
    endif()
endif()

find_package(ASC REQUIRED)

project(gcd123 LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(ASC_ARCH_DIR "aarch64-linux")
else()
    set(ASC_ARCH_DIR "x86_64-linux")
endif()

set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/${ASC_ARCH_DIR}/include")
set(ACL_LIB_DIR "$ENV{ASCEND_HOME_PATH}/lib64")

add_executable(gcd123 op_host/gcd123.asc)

target_include_directories(gcd123 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ACL_INCLUDE_DIR}
    "$ENV{ASCEND_HOME_PATH}/${ASC_ARCH_DIR}/include"
)

target_link_directories(gcd123 PRIVATE
    ${ACL_LIB_DIR}
    "$ENV{ASCEND_HOME_PATH}/${ASC_ARCH_DIR}/lib64"
)

target_link_libraries(gcd123 PRIVATE
    ascendcl
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

# Ascend910B / Atlas A2 对应 dav-2201；若目标机是 A5，改为 dav-3510。
target_compile_options(gcd123 PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)

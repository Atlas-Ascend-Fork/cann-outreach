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
# InplaceRsqrt — CMake 构建配置（Ascend C Kernel 直调）
#
# 目录结构:
#   op_kernel/  Device 侧（inplace_rsqrt_tiling.h + inplace_rsqrt_kernel.asc）
#   op_host/    Host 侧（inplace_rsqrt.asc 含 main 入口 + data_utils.h）
#   scripts/    数据生成 / 精度验证 / 端到端测试 / 性能测试脚本
#
# 可配置项:
#   -DNPU_ARCH=dav-2201   Atlas A2 系列（默认）
#   -DNPU_ARCH=dav-3510   Atlas A5 系列
#   -DUSE_VRSQRT=ON|OFF   ON(默认) 用 vrsqrt；OFF 用等价向量实现 Sqrt+Reciprocal
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(inplace_rsqrt LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# NPU 架构
# ---------------------------------------------------------------------------
if(NOT DEFINED NPU_ARCH OR NPU_ARCH STREQUAL "")
    set(NPU_ARCH "dav-2201")
endif()

option(USE_VRSQRT "Use the vrsqrt vector instruction (AscendC::Rsqrt)" ON)
if(USE_VRSQRT)
    set(VRSQRT_FLAG 1)
else()
    set(VRSQRT_FLAG 0)
endif()

# ---------------------------------------------------------------------------
# CANN 头文件 / 库路径（自动适配 aarch64 与 x86_64 布局）
# ---------------------------------------------------------------------------
if(EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
    set(ASCEND_PLATFORM_PATH "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
elseif(EXISTS "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
    set(ASCEND_PLATFORM_PATH "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
else()
    set(ASCEND_PLATFORM_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

set(ACL_INCLUDE_DIR "${ASCEND_PLATFORM_PATH}/include")
set(ACL_LIB_DIR "$ENV{ASCEND_HOME_PATH}/lib64")

# ============================================================================
# Target: inplace_rsqrt — 直调可执行文件（功能验证 + 性能测量）
# ============================================================================
add_executable(inplace_rsqrt op_host/inplace_rsqrt.asc)

target_include_directories(inplace_rsqrt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ACL_INCLUDE_DIR}
)

target_link_directories(inplace_rsqrt PRIVATE
    ${ACL_LIB_DIR}
    ${ASCEND_PLATFORM_PATH}/lib64
)

target_link_libraries(inplace_rsqrt PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_compile_definitions(inplace_rsqrt PRIVATE
    INPLACE_RSQRT_USE_VRSQRT=${VRSQRT_FLAG}
)

target_compile_options(inplace_rsqrt PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
)

message(STATUS "InplaceRsqrt: NPU_ARCH=${NPU_ARCH}, USE_VRSQRT=${USE_VRSQRT}")
message(STATUS "InplaceRsqrt: ASCEND_PLATFORM_PATH=${ASCEND_PLATFORM_PATH}")

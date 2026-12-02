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
# CMake 构建配置 - AddCustom 算子（Ascend C 直调）
#
# z[i] = x[i] + y[i]，float16，ND 格式，4 维 Shape
# 产物：build/add_custom（可执行文件，内部直接拉起 add_custom_kernel）
# ============================================================================

cmake_minimum_required(VERSION 3.16)

# ASC 语言支持由 CANN 工具链提供，必须先 source set_env.sh
find_package(ASC REQUIRED)

project(add_custom LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/include")
set(ACL_LIB_DIR "$ENV{ASCEND_HOME_PATH}/lib64")

add_executable(add_custom
    op_host/add_custom.asc
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${ACL_INCLUDE_DIR}
)

target_link_directories(add_custom PRIVATE
    ${ACL_LIB_DIR}
)

target_link_libraries(add_custom PRIVATE
    ascendcl
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
)

# 目标芯片架构，与训练营环境保持一致；如现场平台不同，按讲师说明修改
target_compile_options(add_custom PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)

message(STATUS "Build target: add_custom (Ascend C direct-call executable)")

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
# add_custom 算子工程构建配置（Ascend C Kernel 直调）
# ----------------------------------------------------------------------------
# 目录结构：
#   op_kernel/       NPU 计算层（tiling.h + kernel.asc）
#   op_host/         Host 直调层（.asc 入口 + data_utils.h）
#   scripts/         数据生成 / 精度验证脚本
#
# 产物：
#   build/add_custom 直调验证可执行文件
#
# 编译命令：
#   source ${ASCEND_HOME_PATH}/set_env.sh
#   bash build.sh
# ============================================================================

cmake_minimum_required(VERSION 3.16)

# [CONFIG] 目标 NPU 架构
#   dav-2201 = Atlas A2 系列（Ascend 910B）
#   dav-3510 = Atlas A5 系列
# 更多架构差异见 npu-arch 技能文档
set(NPU_ARCH "dav-2201" CACHE STRING "target NPU arch passed to ASC compiler")

# ASC 编译器驱动由 CANN 提供，source set_env.sh 后即可被 find_package 找到
find_package(ASC REQUIRED)

project(add_custom LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH 未设置，请先执行 source <CANN安装目录>/set_env.sh")
endif()
set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}")

# CANN 的目录布局在不同版本 / 安装方式下略有差异：
#   常见 ${ASCEND_HOME_PATH}/aarch64-linux/{include,lib64}
#   部分场景直接是 ${ASCEND_HOME_PATH}/{include,lib64}
if(EXISTS "${ASCEND_HOME}/aarch64-linux/include")
    set(ACL_INCLUDE_DIR "${ASCEND_HOME}/aarch64-linux/include")
    set(ACL_LIB_DIR "${ASCEND_HOME}/aarch64-linux/lib64")
else()
    set(ACL_INCLUDE_DIR "${ASCEND_HOME}/include")
    set(ACL_LIB_DIR "${ASCEND_HOME}/lib64")
endif()

# ============================================================================
# 直调验证可执行文件 build/add_custom
#   op_host/add_custom.asc 内部 #include 了 op_kernel/add_custom_kernel.asc，
#   因此这里只列出 host 侧源文件即可。
# ============================================================================
add_executable(add_custom op_host/add_custom.asc)

target_link_libraries(add_custom PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ACL_INCLUDE_DIR}
)

target_link_directories(add_custom PRIVATE
    ${ACL_LIB_DIR}
)

target_compile_options(add_custom PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
)

# 兜底：若 aclrt* 运行时库没有通过 platform/register 间接带入，这里显式补上 ascendcl。
# 只在库文件确实存在时才链接，避免不同 CANN 版本目录布局差异导致链接报错。
foreach(acl_dir "${ASCEND_HOME}/lib64" "${ASCEND_HOME}/aarch64-linux/lib64" "${ASCEND_HOME}/runtime/lib64")
    if(EXISTS "${acl_dir}/libascendcl.so")
        target_link_directories(add_custom PRIVATE "${acl_dir}")
        target_link_libraries(add_custom PRIVATE ascendcl)
        break()
    endif()
endforeach()

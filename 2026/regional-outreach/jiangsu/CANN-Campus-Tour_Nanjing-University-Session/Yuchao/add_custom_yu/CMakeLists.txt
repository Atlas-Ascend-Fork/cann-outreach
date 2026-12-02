# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED HINTS
    "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "$ENV{ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake")
project(add_custom LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(NPU_ARCH "" CACHE STRING "Actual compiler NPU architecture, e.g. dav-2201")
if(NOT NPU_ARCH)
    message(FATAL_ERROR "Set -DNPU_ARCH=dav-XXXX after checking your target environment")
endif()
add_executable(add_custom op_host/add_custom.asc)
target_include_directories(add_custom PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    "$ENV{ASCEND_HOME_PATH}/include")
target_link_directories(add_custom PRIVATE "$ENV{ASCEND_HOME_PATH}/lib64")
target_compile_options(add_custom PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>)
target_link_libraries(add_custom PRIVATE ascendcl)

#
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

cmake_minimum_required(VERSION 3.10)

project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)

# CANN 工具链根目录（由 build.sh 传入，或从环境变量获取）
if(NOT DEFINED ASCEND_AISTUDIO_HOME)
    if(DEFINED ENV{ASCEND_AISTUDIO_HOME})
        set(ASCEND_AISTUDIO_HOME $ENV{ASCEND_AISTUDIO_HOME})
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_AISTUDIO_HOME $ENV{ASCEND_HOME_PATH})
    else()
        message(FATAL_ERROR "未设置 ASCEND_AISTUDIO_HOME / ASCEND_HOME_PATH，请先执行 source set_env.sh")
    endif()
endif()

# 区分 x86_64 / aarch64 架构
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(ASCEND_ARCH aarch64)
else()
    set(ASCEND_ARCH x86_64)
endif()

message(STATUS "ASCEND_AISTUDIO_HOME: ${ASCEND_AISTUDIO_HOME}")
message(STATUS "ASCEND_ARCH: ${ASCEND_ARCH}")

add_subdirectory(op_host)
add_subdirectory(op_kernel)

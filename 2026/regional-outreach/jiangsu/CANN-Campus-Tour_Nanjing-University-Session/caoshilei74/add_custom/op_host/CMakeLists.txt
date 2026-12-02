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

project(add_custom_host)

set(CMAKE_CXX_STANDARD 17)

if(NOT DEFINED ASCEND_AISTUDIO_HOME)
    if(DEFINED ENV{ASCEND_AISTUDIO_HOME})
        set(ASCEND_AISTUDIO_HOME $ENV{ASCEND_AISTUDIO_HOME})
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_AISTUDIO_HOME $ENV{ASCEND_HOME_PATH})
    else()
        message(FATAL_ERROR "未设置 ASCEND_AISTUDIO_HOME / ASCEND_HOME_PATH，请先执行 source set_env.sh")
    endif()
endif()

if(NOT DEFINED ASCEND_ARCH)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        set(ASCEND_ARCH aarch64)
    else()
        set(ASCEND_ARCH x86_64)
    endif()
endif()

# 引入 CANN 工具链 CMake 模块
include(${ASCEND_AISTUDIO_HOME}/tools/cmake/ascendc.cmake)

# 收集 Host 侧源码
file(GLOB_RECURSE TILING_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc)

file(GLOB_RECURSE REGISTRY_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/registry/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/registry/*.cc)

# 生成 Host 库: libadd_custom_host.so（包含 Tiling 函数与算子注册信息）
add_library(add_custom_host SHARED ${TILING_SRC} ${REGISTRY_SRC})

target_include_directories(add_custom_host
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# 链接算子注册库
target_link_libraries(add_custom_host
    ${ASCEND_AISTUDIO_HOME}/tools/ascend-toolkit/latest/${ASCEND_ARCH}/lib64/libregister.so
)

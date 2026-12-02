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

project(add_custom_kernel)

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

# 引入 CANN 工具链 CMake 模块
include(${ASCEND_AISTUDIO_HOME}/tools/cmake/ascendc.cmake)

# 编译 Kernel: 第一个参数为目标名, 其后为源文件与附加头文件
# （Tiling 头文件与 op_host 共用）
add_ascendc(
    ${PROJECT_NAME}
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/include/add_custom_tiling.h
)

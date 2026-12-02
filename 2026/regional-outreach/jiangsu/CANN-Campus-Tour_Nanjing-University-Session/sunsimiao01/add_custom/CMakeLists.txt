# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: CANN-Open-Software-License-2.0
#
# add_custom build configuration.
# Default target builds the kernel together with the CPU-debug verification
# harness (scripts/test_cpu.cpp) using tikicpulib, so the operator can be
# validated without an NPU. See README.md for the on-device op-build path.
cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
if(NOT EXISTS "${ASCEND_HOME_PATH}")
    message(FATAL_ERROR "ASCEND_HOME_PATH is not set or invalid: '${ASCEND_HOME_PATH}'. Source CANN set_env.sh first.")
endif()

set(tikicpulib_DIR "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake")
find_package(tikicpulib REQUIRED)

set(SOC_VERSION "Ascend910B1" CACHE STRING "Simulated SOC version for CPU debug")
if(NOT TARGET tikicpulib::${SOC_VERSION})
    message(FATAL_ERROR "tikicpulib has no target for SOC_VERSION=${SOC_VERSION}")
endif()

add_executable(add_custom_test
    op_kernel/add_custom.cpp
    scripts/test_cpu.cpp)

target_link_libraries(add_custom_test PRIVATE tikicpulib::${SOC_VERSION})

target_include_directories(add_custom_test PRIVATE
    "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/include"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib"
    "${ASCEND_HOME_PATH}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
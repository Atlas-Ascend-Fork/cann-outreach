# Copyright (c) 2026 AtomGit
# SPDX-License-Identifier: Apache-2.0
# 可选：用 CMake 编译 op_kernel（NPU 开发机 / 已配置 CANN 环境）
cmake_minimum_required(VERSION 3.10)
project(gcd123_kernel CXX)

set(CMAKE_CXX_STANDARD 17)

find_package(CUDAToolkit QUIET)  # 仅作占位；实际编译走 ccec，见 scripts/build_kernel.sh

add_executable(gcd123_kernel
    op_kernel/gcd123.h
    op_kernel/gcd123_t.h
    op_kernel/gcd123_ascendc_t.h
)
target_include_directories(gcd123_kernel PRIVATE op_kernel)

message(STATUS "NOTE: AscendC kernel must be compiled with ccec (see scripts/build_kernel.sh).")
message(STATUS "This CMake target is a placeholder for tooling integration only.")

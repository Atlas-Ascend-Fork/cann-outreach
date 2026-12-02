# ============================================================================
# CMake 构建配置 - Ascend C add_custom 算子 (float16, 2D ND, Kernel 直调)
# ============================================================================
#
# 目录结构:
#   op_kernel/  - NPU 计算层（kernel.asc，纯 kernel）
#   op_host/    - Host 直调层（.asc 入口 + tiling.h + data_utils.h）
#   scripts/    - 测试/验证脚本（gen_data / golden / verify_result）
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

# 工程名
project(add_custom LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(ACL_LIB_DIR "$ENV{ASCEND_HOME_PATH}/lib64")

# ============================================================================
# Target: add_custom 可执行文件（Kernel 直调验证）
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
)

# [CONFIG] NPU 架构配置
# - dav-2201: Atlas A2 系列（默认，如 Ascend 910B）
# - dav-3510: Atlas A5 系列
target_compile_options(add_custom PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)

message(STATUS "add_custom kernel 直调可执行文件 will be built")

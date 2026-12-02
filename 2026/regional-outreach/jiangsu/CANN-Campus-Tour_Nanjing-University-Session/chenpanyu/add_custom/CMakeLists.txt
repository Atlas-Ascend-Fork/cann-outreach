# ============================================================================
# add_custom 算子工程顶层 CMake 配置
#
# 算子：z = x + y（float16，ND，2 维 [N2, N1]）
#
# 职责：
#   - 解析 CANN 环境（ASCEND_HOME_PATH）与目标芯片（ASCEND_CHIP）；
#   - 设置全局编译选项与产物输出目录；
#   - 添加 op_host / op_kernel 两个子工程。
#
# 由 build.sh 调用，也可手动执行：
#   cmake -S . -B build -DASCEND_HOME_PATH=<CANN 工具包路径> -DASCEND_CHIP=Ascend910B
#   cmake --build build
# ============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom_op CXX)

# ---------------------------------------------------------------------------
# CANN 环境解析
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

# 目标芯片（默认 Ascend910B，可通过 -DASCEND_CHIP=xxx 覆盖）
if(NOT DEFINED ASCEND_CHIP)
    set(ASCEND_CHIP "Ascend910B")
endif()

message(STATUS "ASCEND_HOME_PATH : ${ASCEND_HOME_PATH}")
message(STATUS "TARGET CHIP      : ${ASCEND_CHIP}")

# ---------------------------------------------------------------------------
# 全局编译选项
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 产物输出目录（子工程使用）
set(OP_HOST_OUTPUT_DIR   ${CMAKE_BINARY_DIR}/op_host)
set(OP_KERNEL_OUTPUT_DIR ${CMAKE_BINARY_DIR}/op_kernel)

# ---------------------------------------------------------------------------
# 子工程
# ---------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

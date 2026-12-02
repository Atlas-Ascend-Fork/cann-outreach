# =============================================================================
# InplaceRsqrt 算子 —— 顶层 CMake 配置
#
# 通过 -DASCEND_TOOLKIT_HOME 传入 CANN toolkit 根目录（也可用同名环境变量）。
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(InplaceRsqrt LANGUAGES CXX)

# -----------------------------------------------------------------------------
# CANN toolkit 路径
# -----------------------------------------------------------------------------
if(NOT DEFINED ASCEND_TOOLKIT_HOME)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_TOOLKIT_HOME $ENV{ASCEND_TOOLKIT_HOME})
    else()
        set(ASCEND_TOOLKIT_HOME "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
if(NOT EXISTS "${ASCEND_TOOLKIT_HOME}")
    message(FATAL_ERROR "ASCEND_TOOLKIT_HOME 不存在: ${ASCEND_TOOLKIT_HOME}")
endif()
message(STATUS "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}")

set(CANN_INCLUDE "${ASCEND_TOOLKIT_HOME}/include")
set(CANN_LIB "${ASCEND_TOOLKIT_HOME}/lib64")

# -----------------------------------------------------------------------------
# 通用编译选项
# -----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 产物目录
set(OP_PACKAGE_DIR "${CMAKE_BINARY_DIR}/op_packages")
file(MAKE_DIRECTORY "${OP_PACKAGE_DIR}")

# -----------------------------------------------------------------------------
# 子模块
# -----------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# Gcd123 自定义算子顶层构建配置。
# 布局参照 CANN FrameworkLaunch 自定义算子示例。
cmake_minimum_required(VERSION 3.16.0)
project(gcd123_op)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# CANN 工具链路径（可用 -DASCEND_PATH=xxx 或环境变量 ASCEND_TOOLKIT_HOME 覆盖）
if(NOT DEFINED ASCEND_PATH)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_PATH $ENV{ASCEND_TOOLKIT_HOME})
    else()
        set(ASCEND_PATH /usr/local/Ascend/ascend-toolkit/latest)
    endif()
endif()
set(ASCEND_PATH ${ASCEND_PATH} CACHE PATH "CANN toolkit path")

# 目标 AI 处理器 SoC 型号（如 ascend910b4）
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b4" CACHE STRING "Target SoC version")
endif()

list(APPEND CMAKE_MODULE_PATH
    ${ASCEND_PATH}/compiler/cmake
    ${ASCEND_PATH}/lib64/cmake
    ${ASCEND_PATH}/cmake)

message(STATUS "ASCEND_PATH = ${ASCEND_PATH}")
message(STATUS "SOC_VERSION = ${SOC_VERSION}")

find_package(okn-env REQUIRED)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

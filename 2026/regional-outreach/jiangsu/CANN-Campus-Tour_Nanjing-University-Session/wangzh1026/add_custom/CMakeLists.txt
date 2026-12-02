# add_custom 算子顶层 CMake 配置
cmake_minimum_required(VERSION 3.13)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)

# Ascend CANN 根目录（优先取命令行 -D 传入值，其次取环境变量）
if (NOT DEFINED ASCEND_HOME OR "${ASCEND_HOME}" STREQUAL "")
    if (DEFINED ENV{ASCEND_HOME})
        set(ASCEND_HOME $ENV{ASCEND_HOME})
    endif ()
endif ()

# 目标 SoC 版本（可被命令行覆盖）
if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B" CACHE STRING "Target SoC version")
endif ()

# 添加子目录
add_subdirectory(op_host)
add_subdirectory(op_kernel)

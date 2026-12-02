# Gcd123 自定义算子顶层 CMake 配置
# 构建流程（CANN 自定义算子 FrameworkLaunch 标准工程）：
#   cmake .. -DSOC_VERSION=<soc> && make -j binary package
cmake_minimum_required(VERSION 3.16.0)
project(gcd123_op)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# CANN 安装路径（source setenv.bash 后由环境变量 ASCEND_TOOLKIT_HOME 提供）
if(NOT DEFINED ASCEND_PATH)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_PATH $ENV{ASCEND_TOOLKIT_HOME})
    else()
        set(ASCEND_PATH /usr/local/Ascend/ascend-toolkit/latest)
    endif()
endif()

# 目标 AI 处理器型号，如 ascend910b4 / ascend910_93 / ascend310b3
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b4" CACHE STRING "Target SoC version")
endif()

list(APPEND CMAKE_MODULE_PATH ${ASCEND_PATH}/compiler/cmake
                             ${ASCEND_PATH}/lib64/cmake
                             ${ASCEND_PATH}/cmake)

find_package(okn-env REQUIRED)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

# gcd123 算子工程 CMakeLists
# 用法：bash build.sh [SOC_VERSION]，或手动 cmake；RUN_MODE 支持 npu / cpu
cmake_minimum_required(VERSION 3.16)
project(gcd123)

set(CMAKE_CXX_STANDARD 17)
set(RUN_MODE "npu" CACHE STRING "run mode: npu / cpu")
set(SOC_VERSION "Ascend910B1" CACHE STRING "Ascend SoC version")

if(RUN_MODE STREQUAL "cpu")
    # CPU 调试模式（ASCENDC_CPU_DEBUG）：用 gcc 直接编译 host + kernel 源
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DASCENDC_CPU_DEBUG")
    add_library(gcd123_cpu STATIC
        op_kernel/gcd123.cpp
        op_host/gcd123.cpp)
    target_include_directories(gcd123_cpu PRIVATE op_host)
else()
    # NPU 模式：使用 CANN 的 ai_cmake 编译核函数
    set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN package path")
    if(NOT CANN_ROOT)
        message(FATAL_ERROR "ASCEND_HOME_PATH not set, please source set_env.sh first")
    endif()
    list(APPEND CMAKE_MODULE_PATH ${CANN_ROOT}/compiler/cmake)
    find_package(cann)
    if(NOT cann_FOUND)
        message(FATAL_ERROR "cann package not found, please check ASCEND_HOME_PATH")
    endif()

    # kernel 侧：ascendc_library 由 CANN 提供的 cmake 模块驱动 ccec 编译
    ascendc_library(gcd123_kernels STATIC
        op_kernel/gcd123.cpp)

    # host 侧：算子原型注册 / shape 推导 / tiling 计算
    # （运行期符号由 CANN 运行时库解析，source set_env.sh 后加载）
    add_library(gcd123_host SHARED
        op_host/gcd123.cpp)
    target_include_directories(gcd123_host PRIVATE
        ${CANN_ROOT}/include
        op_host)
endif()

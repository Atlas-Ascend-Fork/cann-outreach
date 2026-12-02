# Gcd123 算子构建配置
cmake_minimum_required(VERSION 3.16.0)

project(gcd123)

# CANN Toolkit 路径（由 build.sh 或环境变量 ASCEND_HOME_PATH 提供）
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

set(CANN_ROOT ${ASCEND_HOME_PATH})
message(STATUS "CANN_ROOT = ${CANN_ROOT}")

set(TARGET "asburnout" CACHE STRING "build target")
set(VERSION "8.0.RC1" CACHE STRING "CANN version")

# 头文件路径
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CANN_ROOT}/include
    ${CANN_ROOT}/include/tikcpp
    ${CANN_ROOT}/include/aicpu
    ${CANN_ROOT}/include/ops
    ${CANN_ROOT}/include/exegraph
)

# Host 侧源文件
file(GLOB_RECURSE HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# Kernel 侧源文件（AI Core）
file(GLOB_RECURSE KERNEL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# 1) Host 侧库：算子实现与 tiling
add_library(gcd123_host SHARED ${HOST_SOURCES})
target_compile_definitions(gcd123_host PRIVATE
    ASCENDC_CPU_DEBUG=0
)
target_link_directories(gcd123_host PRIVATE
    ${CANN_ROOT}/lib64
)

# 2) Kernel 侧对象（供算子打包引用）
add_library(gcd123_kernel OBJECT ${KERNEL_SOURCES})
target_compile_definitions(gcd123_kernel PRIVATE
    ASCENDC_CPU_DEBUG=0
)
target_compile_options(gcd123_kernel PRIVATE
    -std=c++17
    -fno-exceptions
    -fno-rtti
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        DESTINATION ${CMAKE_INSTALL_PREFIX}/op_host)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        DESTINATION ${CMAKE_INSTALL_PREFIX}/op_kernel)

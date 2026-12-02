cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-fPIC -O2 -std=c++14 -D_GLIBCXX_USE_CXX11_ABI=0")

# CANN 软件包路径（可用 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖）
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit path")
endif()

# 目标芯片型号（可用 -DSOC_VERSION=xxx 覆盖）
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1" CACHE STRING "Ascend SoC version")
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "SOC_VERSION: ${SOC_VERSION}")

include_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/runtime
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/aicpu
    ${ASCEND_CANN_PACKAGE_PATH}/include/expert
    ${ASCEND_CANN_PACKAGE_PATH}/include/profiling
)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

file(GLOB HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# Host 侧：tiling 实现编译为动态库
add_library(cust_optiling SHARED ${HOST_SRC_FILES})
target_link_libraries(cust_optiling PRIVATE
    -lgraph
    -lregister
    -ltiling
    -lplatform
    -lascend_protobuf
    -lc_sec
)

# Kernel 侧：Ascend C kernel 源码目标
# 在真实 NPU 环境下由 CANN 工具链（ccec）完成 AI Core 二进制的最终编译打包
add_library(cust_kernels SHARED ${KERNEL_SRC_FILES})
set_target_properties(cust_kernels PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(cust_kernels PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_compile_definitions(cust_kernels PRIVATE SOC_VERSION="${SOC_VERSION}")

cmake_minimum_required(VERSION 3.16.0)
project(relu_op)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_SKIP_RPATH TRUE)

# CANN 包路径：优先使用环境变量 ASCEND_HOME_PATH
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
else()
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
endif()

# SoC 型号：由 build.sh 通过 -DSOC_VERSION 传入
if(NOT SOC_VERSION)
    set(SOC_VERSION "Ascend910B1" CACHE STRING "Ascend SoC Version" FORCE)
endif()

add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

message(STATUS "CANN package path: ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "SoC version: ${SOC_VERSION}")

# ---------------- Host 侧算子实现 -> librelu_custom.so ----------------
file(GLOB HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(relu_custom SHARED ${HOST_SRC_FILES})

target_include_directories(relu_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
    ${ASCEND_CANN_PACKAGE_PATH}/include/register
    ${ASCEND_CANN_PACKAGE_PATH}/include/runtime
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
)

target_link_directories(relu_custom PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(relu_custom PRIVATE
    ascendcl
    register
    tilingapi
    c_sec
)

# ---------------- Kernel 侧算子实现 -> aicore kernel ----------------
# ascendc_library 由 CANN Toolkit 提供，负责将 op_kernel 编译为对应 SoC 的算子
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/ascend.cmake)

file(GLOB KERNEL_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

ascendc_library(relu_custom_kernel SHARED ${KERNEL_SRC_FILES})
target_include_directories(relu_custom_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

add_custom_target(all ALL DEPENDS relu_custom relu_custom_kernel)

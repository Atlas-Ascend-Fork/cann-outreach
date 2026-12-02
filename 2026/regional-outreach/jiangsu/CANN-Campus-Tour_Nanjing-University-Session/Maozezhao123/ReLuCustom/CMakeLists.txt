cmake_minimum_required(VERSION 3.16)
project(ReLuCustom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

if(RUN_MODE STREQUAL "npu" OR RUN_MODE STREQUAL "cpu")
    message(STATUS "RUN_MODE = ${RUN_MODE}")
endif()

# 设备侧 kernel：编译为 AscendC kernel 库
add_library(relu_kernel SHARED ${KERNEL_SRC})

# Host 侧：算子注册 + tiling
add_library(relu_host SHARED ${HOST_SRC})
target_include_directories(relu_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
)

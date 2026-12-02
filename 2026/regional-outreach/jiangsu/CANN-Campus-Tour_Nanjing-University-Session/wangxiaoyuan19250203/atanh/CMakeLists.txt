cmake_minimum_required(VERSION 3.12)
project(atanh)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

if(NOT DEFINED TARGET_PLATFORM)
    set(TARGET_PLATFORM CPU)
endif()

# 引入 CANN 提供的 AscendC 构建宏
include(${ASCEND_CANN_PACKAGE_PATH}/tools/ascendc/build/ascendc.cmake)

file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

ascendc_library(atanh_kernels SHARED ${KERNEL_SRC})
ascendc_operator_library(atanh SHARED ${HOST_SRC})

target_include_directories(atanh PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

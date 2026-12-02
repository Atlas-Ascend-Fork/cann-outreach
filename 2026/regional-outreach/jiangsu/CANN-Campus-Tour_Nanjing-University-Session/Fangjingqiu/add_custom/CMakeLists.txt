cmake_minimum_required(VERSION 3.16)
project(add_custom)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE "Release")

# CANN 工具包路径（可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖）
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
list(APPEND CMAKE_MODULE_PATH ${ASCEND_CANN_PACKAGE_PATH}/tools/cmake)
find_package(ascendc REQUIRED)

# NPU 侧算子内核库
ascendc_library(${PROJECT_NAME}_npu STATIC add_custom.cpp)

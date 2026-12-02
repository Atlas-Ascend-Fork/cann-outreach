cmake_minimum_required(VERSION 3.10.2)
project(atanh_kernel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN toolkit路径, 可通过 -DASCEND_HOME_PATH=xxx 覆盖
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

# 设备侧kernel库, 由 bisheng 编译器编译 (在 build.sh 中指定 CMAKE_CXX_COMPILER)
add_library(atanh_kernel SHARED atanh_kernel.cpp)
set_target_properties(atanh_kernel PROPERTIES PREFIX "lib")
set_target_properties(atanh_kernel PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../build)

target_include_directories(atanh_kernel PRIVATE
    ${ASCEND_HOME_PATH}/include
)

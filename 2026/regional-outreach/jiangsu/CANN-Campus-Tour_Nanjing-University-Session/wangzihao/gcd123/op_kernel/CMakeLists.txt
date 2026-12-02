cmake_minimum_required(VERSION 3.16)
project(gcd123_kernel CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit install path")

file(GLOB KERNEL_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# 由 build.sh 通过 CANN 定制的 aic 编译流程编译本目标（bisheng/aicc 工具链）
add_library(gcd123_kernel OBJECT ${KERNEL_SRC_FILES})
target_include_directories(gcd123_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

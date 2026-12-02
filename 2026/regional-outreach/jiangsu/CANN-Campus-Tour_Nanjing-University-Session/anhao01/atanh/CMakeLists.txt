cmake_minimum_required(VERSION 3.16.0)
project(atanh_custom_op)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径，可通过 -DASCEND_CANN_PACKAGE_PATH=... 或环境变量指定
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "Path to CANN package")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

set(CANN_INCLUDE_DIR "${ASCEND_CANN_PACKAGE_PATH}/include")
set(CANN_LIB_DIR "${ASCEND_CANN_PACKAGE_PATH}/lib64")

# Kernel 侧源文件
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
# Host 侧源文件
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# Kernel 侧：使用 CANN 提供的 ascendc_library 编译为 AI Core 代码
ascendc_library(atanh_kernel STATIC
    RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${KERNEL_SRC}
)

# Host 侧：算子注册、shape 推导与 tiling
add_library(atanh SHARED ${HOST_SRC})
target_include_directories(atanh PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_INCLUDE_DIR}
)
target_link_directories(atanh PRIVATE ${CANN_LIB_DIR})
target_link_libraries(atanh PRIVATE
    atanh_kernel
    graph
    register
    tiling_api
    platform
)

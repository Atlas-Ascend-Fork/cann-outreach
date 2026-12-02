cmake_minimum_required(VERSION 3.12)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED CANN_ROOT)
    set(CANN_ROOT /usr/local/Ascend/ascend-toolkit/latest)
endif()

set(CMAKE_BUILD_TYPE Release)

# Host 侧源码与头文件目录
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_ROOT}/include
    ${CANN_ROOT}/include/graph
    ${CANN_ROOT}/runtime/include
)

add_library(add_custom SHARED ${HOST_SRC})
target_link_libraries(add_custom PRIVATE
    runtime
    ascend_protobuf
    c_sec
)

# Kernel 侧（AI Core）源码
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
add_library(add_custom_kernel OBJECT ${KERNEL_SRC})
target_include_directories(add_custom_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_ROOT}/include
)
target_compile_options(add_custom_kernel PRIVATE -ffunction-sections -fdata-sections)

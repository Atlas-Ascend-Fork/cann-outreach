cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

# Host 侧源文件
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
# Kernel 侧源文件
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/exe_graph
    ${ASCEND_CANN_PACKAGE_PATH}/runtime
)

link_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/stub
)

add_library(add_custom_host SHARED ${HOST_SRC})
target_link_libraries(add_custom_host PRIVATE
    graph
    register
    exe_graph
    ascend_protobuf
    c_sec
)

add_library(add_custom_kernel_obj OBJECT ${KERNEL_SRC})
target_compile_options(add_custom_kernel_obj PRIVATE
    -O2 -std=c++14 --diag_error=warning
)

add_custom_target(custom_op ALL
    DEPENDS add_custom_host add_custom_kernel_obj
)

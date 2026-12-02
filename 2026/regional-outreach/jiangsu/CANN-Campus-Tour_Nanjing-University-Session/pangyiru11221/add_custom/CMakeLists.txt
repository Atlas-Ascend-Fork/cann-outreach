cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)

if(NOT ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR "请通过 -DASCEND_CANN_PACKAGE_PATH=xxx 指定 CANN Toolkit 路径")
endif()

# 头文件搜索路径：CANN runtime / kernel 头文件
include_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/exe_graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/register
    ${CMAKE_CURRENT_SOURCE_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

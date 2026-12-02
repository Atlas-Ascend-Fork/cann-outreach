cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径，可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 指定
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

add_subdirectory(op_host)
add_subdirectory(op_kernel)

# 将编译产物统一安装到 build_out 目录
set(OUTPUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build_out)
install(TARGETS cust_optiling
        LIBRARY DESTINATION ${OUTPUT_DIR}/op_host)

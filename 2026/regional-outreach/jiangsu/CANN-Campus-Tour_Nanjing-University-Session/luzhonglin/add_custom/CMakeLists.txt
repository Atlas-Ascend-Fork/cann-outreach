cmake_minimum_required(VERSION 3.16.0)
project(add_custom LANGUAGES CXX)

# add_custom 自定义算子工程构建入口。
# 实际构建请优先使用同目录的 build.sh（脚本会检查 CANN 环境并调用本文件）。
find_package(ASC REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT "ascend910b")
endif()

set(package_name "add_custom")

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

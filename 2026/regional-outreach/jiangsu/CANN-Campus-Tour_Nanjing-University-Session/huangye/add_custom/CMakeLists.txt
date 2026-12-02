# add_custom 算子顶层构建脚本
# 需在装有昇腾 CANN 工具链（ccec 编译器、ASCEND_HOME_PATH 环境变量已设置）的环境下构建
cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "请先 source CANN 环境变量，例如：source ~/Ascend/ascend-toolkit/set_env.sh")
endif()
set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})

message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

add_subdirectory(op_kernel)
add_subdirectory(op_host)

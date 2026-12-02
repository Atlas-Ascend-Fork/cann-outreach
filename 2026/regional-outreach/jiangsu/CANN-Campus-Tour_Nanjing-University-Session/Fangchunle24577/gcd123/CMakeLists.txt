# Gcd123 自定义算子工程顶层 CMake
# 依赖 CANN 环境：构建前先 source $ASCEND_HOME_PATH/set_env.sh
cmake_minimum_required(VERSION 3.13)
project(gcd123 CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if(NOT ASCEND_HOME_PATH)
    message(FATAL_ERROR "未设置 ASCEND_HOME_PATH，请先执行: source <CANN安装目录>/set_env.sh")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

add_compile_definitions(ASCENDC)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

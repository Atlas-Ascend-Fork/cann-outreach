# add_custom Ascend C kernel 编译
# 前置条件：已 source CANN toolkit 的 set_env.sh（提供 ASCEND_AICPU_HOME）
cmake_minimum_required(VERSION 3.10)
project(add_custom_kernel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_AICPU_HOME})
    message(FATAL_ERROR "ASCEND_AICPU_HOME 未设置，请先执行 source <ascend-toolkit>/set_env.sh")
endif()
set(ASCEND_AICPU_HOME $ENV{ASCEND_AICPU_HOME})

# Ascend C kernel 由 Ascend C 工具链编译，链接 ascendc 库
add_library(add_custom_kernel SHARED src/add_custom_kernel.cpp)
target_include_directories(add_custom_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${ASCEND_AICPU_HOME}/include
)
target_link_directories(add_custom_kernel PRIVATE ${ASCEND_AICPU_HOME}/lib64)
target_link_libraries(add_custom_kernel PRIVATE ascendc)

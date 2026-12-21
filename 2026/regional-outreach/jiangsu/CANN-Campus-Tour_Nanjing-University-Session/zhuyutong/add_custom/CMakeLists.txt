cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

# CANN 自定义算子工程配置。
# 实际编译由 build.sh 调用 ascendc 与 CANN 构建工具完成；
# 本 CMakeLists.txt 仅用于 IDE 索引与工程配置。

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Host 侧源码
set(HOST_SOURCES
    op_host/add_custom.cpp
)

# Kernel 侧源码（由 ascendc 编译，此处仅作索引）
set(KERNEL_SOURCES
    op_kernel/add_custom.cpp
)

add_library(add_custom_host STATIC ${HOST_SOURCES})
target_include_directories(add_custom_host PRIVATE
    op_host
    ${ASCEND_HOME}/aarch64-linux/ascendc/include
    ${ASCEND_HOME}/aarch64-linux/include
)
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -Wall")

# 包含目录
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# Host 侧源文件
set(HOST_SOURCES
    op_host/add_custom_host.cpp
)

# Kernel 侧源文件
set(KERNEL_SOURCES
    op_kernel/add_custom_kernel.cpp
)

# 创建共享库
add_library(add_custom SHARED
    ${HOST_SOURCES}
)

# 设置输出目录
set_target_properties(add_custom PROPERTIES
    OUTPUT_NAME "libadd_custom"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 安装规则
install(TARGETS add_custom
    LIBRARY DESTINATION lib
)

# 打印构建信息
message(STATUS "Building AddCustom operator")
message(STATUS "Source directory: ${CMAKE_CURRENT_SOURCE_DIR}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
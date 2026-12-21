# -*- cmake -*-
# add_custom 算子构建配置
#
# 本 CMakeLists.txt 定义 add_custom 算子的构建规则。
# 编译产物包括：
# - Host 侧算子动态库（.so）
# - Kernel 侧算子二进制（.om，需配合 ATC 工具转换）
#
# 依赖：
# - CANN Toolkit（提供 ascendc 编译器）
# - CMake 3.10+

cmake_minimum_required(VERSION 3.10)
project(add_custom LANGUAGES CXX)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -O2")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O2 -DNDEBUG")

# 检测 CANN 安装路径
if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_TOOLKIT_HOME $ENV{ASCEND_TOOLKIT_HOME})
else()
    set(ASCEND_TOOLKIT_HOME "/usr/local/Ascend/ascend-toolkit/latest")
endif()

message(STATUS "ASCEND_TOOLKIT_HOME: ${ASCEND_TOOLKIT_HOME}")

# 检查 CANN 路径是否存在
if(NOT EXISTS ${ASCEND_TOOLKIT_HOME})
    message(WARNING "CANN Toolkit 路径不存在：${ASCEND_TOOLKIT_HOME}")
    message(WARNING "请设置 ASCEND_TOOLKIT_HOME 环境变量")
endif()

# 包含 CANN 头文件路径
include_directories(
    ${ASCEND_TOOLKIT_HOME}/include
    ${ASCEND_TOOLKIT_HOME}/include/experiment
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# 链接 CANN 库
link_directories(
    ${ASCEND_TOOLKIT_HOME}/lib64
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)

# 设置输出目录
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# 构建 Host 侧算子
add_library(add_custom_host SHARED
    op_host/add_custom.cpp
)

target_link_libraries(add_custom_host
    ascendcl
    cann
)

# 设置 Host 库属性
set_target_properties(add_custom_host PROPERTIES
    OUTPUT_NAME "add_custom_host"
    VERSION 1.0.0
    SOVERSION 1
)

# 构建 Kernel 侧算子
# 注意：Kernel 侧需要使用 ascendc 编译器（ccec），而非标准 C++ 编译器
# 此处仅为示例，实际应使用自定义命令调用 ccec
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/add_custom_kernel.o
    COMMAND ${ASCEND_TOOLKIT_HOME}/bin/ccec
        --aicore-flags "-O2"
        -c ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
        -o ${CMAKE_BINARY_DIR}/add_custom_kernel.o
        -I${ASCEND_TOOLKIT_HOME}/include
        -I${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    DEPENDS op_kernel/add_custom.cpp
    COMMENT "编译 Kernel 侧算子..."
)

# 创建 Kernel 编译目标
add_custom_target(add_custom_kernel ALL
    DEPENDS ${CMAKE_BINARY_DIR}/add_custom_kernel.o
)

# 安装规则
install(TARGETS add_custom_host
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES
    ${CMAKE_BINARY_DIR}/add_custom_kernel.o
    DESTINATION lib
)

# 打印配置信息
message(STATUS "")
message(STATUS "=== add_custom 算子构建配置 ===")
message(STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")
message(STATUS "CMAKE_CXX_STANDARD: ${CMAKE_CXX_STANDARD}")
message(STATUS "ASCEND_TOOLKIT_HOME: ${ASCEND_TOOLKIT_HOME}")
message(STATUS "输出目录：${CMAKE_BINARY_DIR}")
message(STATUS "")
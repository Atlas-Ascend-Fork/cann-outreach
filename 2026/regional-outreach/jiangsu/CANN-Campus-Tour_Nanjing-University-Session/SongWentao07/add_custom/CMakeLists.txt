# -*- coding: utf-8 -*-
# add_custom 算子 CMake 构建配置
# 
# 该文件定义 add_custom 算子的编译规则，包括：
# - Host 侧代码编译
# - Kernel 侧代码编译
# - 依赖库配置
# - 安装规则

cmake_minimum_required(VERSION 3.10)
project(add_custom VERSION 1.0.0 LANGUAGES CXX)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置输出目录
set(CMAKE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# 检查 CANN 环境
if(NOT DEFINED ASCEND_HOME_PATH)
    message(FATAL_ERROR "ASCEND_HOME_PATH 未定义，请设置环境变量")
endif()

message(STATUS "CANN 路径: ${ASCEND_HOME_PATH}")

# 设置包含目录
include_directories(
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/ascendc
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# 设置库目录
link_directories(
    ${ASCEND_HOME_PATH}/lib64
)

# ============================================================================
# Host 侧编译配置
# ============================================================================

set(HOST_SOURCES
    op_host/add_custom.cpp
    op_host/add_custom_tiling.cpp
)

set(HOST_HEADERS
    op_host/add_custom_tiling.h
)

# 创建 Host 侧库
add_library(add_custom_host SHARED ${HOST_SOURCES} ${HOST_HEADERS})

target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

target_link_libraries(add_custom_host
    ascendc
    acl
    opapi
)

set_target_properties(add_custom_host PROPERTIES
    OUTPUT_NAME "add_custom"
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
)

# ============================================================================
# Kernel 侧编译配置
# ============================================================================

set(KERNEL_SOURCES
    op_kernel/add_custom_kernel.cpp
    op_kernel/add_custom_kernel_op.cpp
)

set(KERNEL_HEADERS
    op_kernel/add_custom_kernel.h
)

# 创建 Kernel 侧库（使用 CANN 编译器）
add_library(add_custom_kernel SHARED ${KERNEL_SOURCES} ${KERNEL_HEADERS})

target_include_directories(add_custom_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host  # 包含 tiling 头文件
)

target_link_libraries(add_custom_kernel
    ascendc
    runtime
)

set_target_properties(add_custom_kernel PROPERTIES
    OUTPUT_NAME "add_custom_kernel"
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
)

# 设置 Kernel 编译选项（使用 CANN 编译器）
if(DEFINED CANN_COMPILER)
    set_target_properties(add_custom_kernel PROPERTIES
        COMPILE_OPTIONS "--npu;--aicore"
    )
endif()

# ============================================================================
# 安装配置
# ============================================================================

# 安装 Host 侧库
install(TARGETS add_custom_host
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# 安装 Kernel 侧库
install(TARGETS add_custom_kernel
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# 安装头文件
install(FILES
    op_host/add_custom_tiling.h
    op_kernel/add_custom_kernel.h
    DESTINATION include/add_custom
)

# 安装 CMake 配置文件
install(EXPORT add_customTargets
    FILE add_customTargets.cmake
    NAMESPACE add_custom::
    DESTINATION lib/cmake/add_custom
)

# ============================================================================
# 自定义目标（可选）
# ============================================================================

# 创建打包目标
add_custom_target(package
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/package
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_BINARY_DIR}/lib
        ${CMAKE_BINARY_DIR}/package/lib
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_BINARY_DIR}/include
        ${CMAKE_BINARY_DIR}/package/include
    DEPENDS add_custom_host add_custom_kernel
    COMMENT "打包算子库和头文件"
)

# 创建测试目标
add_custom_target(test
    COMMAND ${CMAKE_COMMAND} -E echo "运行测试..."
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_add_custom.py
    DEPENDS add_custom_host
    COMMENT "执行算子测试"
)

# ============================================================================
# 打印配置信息
# ============================================================================

message(STATUS "")
message(STATUS "========================================")
message(STATUS "add_custom 算子构建配置")
message(STATUS "========================================")
message(STATUS "版本: ${PROJECT_VERSION}")
message(STATUS "构建类型: ${CMAKE_BUILD_TYPE}")
message(STATUS "安装前缀: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "CANN 路径: ${ASCEND_HOME_PATH}")
message(STATUS "========================================")
message(STATUS "")
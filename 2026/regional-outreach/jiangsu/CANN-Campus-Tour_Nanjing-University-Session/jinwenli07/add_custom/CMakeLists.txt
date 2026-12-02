# =============================================================================
# add_custom 顶层构建配置
#
# 职责：
#   1. 检测 CANN 环境变量（ASCEND_HOME_PATH）
#   2. 编译 Kernel 侧（Ascend C，使用 CANN 内置 bisheng 编译器）
#   3. 编译 Host 侧（g++，链接 op_def / register 等 CANN 库）
#   4. 打包生成可直接导入的算子包 build/pkg/add_custom
#
# 用法（在工程根目录执行）：
#   source ${ASCEND_HOME_PATH}/set_env.sh
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
# 或直接： bash build.sh
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES CXX)

# -----------------------------------------------------------------------------
# 0. CANN 环境检测
# -----------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME "$ENV{ASCEND_TOOLKIT_HOME}" CACHE PATH "CANN toolkit root")
endif()

if(NOT ASCEND_HOME OR NOT EXISTS "${ASCEND_HOME}")
    message(FATAL_ERROR
        "ASCEND_HOME_PATH is not set or does not exist.\n"
        "Please source the CANN environment first, e.g.:\n"
        "    source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()
message(STATUS "Using CANN home: ${ASCEND_HOME}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 交付产物输出根目录：build/pkg/add_custom
set(ADD_CUSTOM_PKG_DIR ${CMAKE_BINARY_DIR}/pkg/add_custom)

# -----------------------------------------------------------------------------
# 1. Kernel 侧（Ascend C）
# -----------------------------------------------------------------------------
add_subdirectory(op_kernel)

# -----------------------------------------------------------------------------
# 2. Host 侧
# -----------------------------------------------------------------------------
add_subdirectory(op_host)

# -----------------------------------------------------------------------------
# 3. 打包：组装可直接导入 CANN 的算子包
# -----------------------------------------------------------------------------
add_custom_target(add_custom_package ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${ADD_CUSTOM_PKG_DIR}/kernel
    COMMAND ${CMAKE_COMMAND} -E make_directory ${ADD_CUSTOM_PKG_DIR}/op_host
    COMMAND ${CMAKE_COMMAND} -E make_directory ${ADD_CUSTOM_PKG_DIR}/op_def
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_BINARY_DIR}/op_kernel/add_custom_kernel.o
            ${ADD_CUSTOM_PKG_DIR}/kernel/add_custom_kernel.o
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_BINARY_DIR}/op_host/libadd_custom_host.so
            ${ADD_CUSTOM_PKG_DIR}/op_host/libadd_custom_host.so
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/op_def/add_custom.json
            ${ADD_CUSTOM_PKG_DIR}/op_def/add_custom.json
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h
            ${ADD_CUSTOM_PKG_DIR}/op_host/add_custom_tiling.h
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.cpp
            ${ADD_CUSTOM_PKG_DIR}/op_host/add_custom_tiling.cpp
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cc
            ${ADD_CUSTOM_PKG_DIR}/op_host/add_custom.cc
    COMMENT "Packaging add_custom operator into ${ADD_CUSTOM_PKG_DIR}"
    DEPENDS add_custom_kernel add_custom_host
)

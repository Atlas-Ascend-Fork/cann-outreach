# ------------------------------------------------------------------------------
# add_custom 算子工程顶层 CMake 配置
#
# 构建流程:
#   1. op_kernel  —— 用 Ascend C 编译器编译 Kernel 目标文件 (add_custom.o)
#   2. op_host    —— 解析 op_def、编译 tiling 动态库并组装算子包
#
# 依赖: 需在构建前 source CANN 环境 (见 build.sh)，注入 ASCEND_HOME_PATH。
# ------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)
project(add_custom)

# CANN 工具链根目录（由 build.sh 通过 -D 注入或取自环境变量）
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()

message(STATUS "=== Building add_custom operator ===")
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# 主机侧 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 统一产物输出目录
set(LIB_OUTPUT_DIR ${CMAKE_BINARY_DIR}/op_host/lib64)
file(MAKE_DIRECTORY ${LIB_OUTPUT_DIR})

# 先编译 Kernel，再构建 Host（Host 需引用 Kernel 的目标文件进行打包）
add_subdirectory(op_kernel)
add_subdirectory(op_host)

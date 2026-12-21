# add_custom 算子构建配置
#
# 说明:
#   本 CMakeLists.txt 定义算子 Host 侧与 Kernel 侧的编译规则。
#   - Host 侧: 使用 CANN 提供的 Ascend C Host 编译器（aclnn / tIK 风格）编译为共享库;
#   - Kernel 侧: 使用 Ascend C Kernel 编译器（bisheng / cce）编译为 .om 或 .o, 由构建脚本打包。
#   具体编译命令见 build.sh, 本文件仅做目标定义与依赖声明。

cmake_minimum_required(VERSION 3.16)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---- 可配置项 ----
# ASCEND_TOOLKIT_HOME: CANN 安装路径, 默认 /usr/local/Ascend/ascend-toolkit/latest
if(NOT DEFINED ASCEND_TOOLKIT_HOME)
    set(ASCEND_TOOLKIT_HOME "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "Path to Ascend toolkit")
endif()
if(NOT DEFINED SOC_VERSION)
    # 默认 SoC 版本, 可通过 -DSOC_VERSION=xxx 覆盖（如 Ascend310B1 / Ascend910B）
    set(SOC_VERSION "Ascend310B" CACHE STRING "SoC version for kernel compilation")
endif()

message(STATUS "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}")
message(STATUS "SOC_VERSION         = ${SOC_VERSION}")

# ---- 头文件搜索路径 ----
include_directories(
    ${ASCEND_TOOLKIT_HOME}/include
    ${ASCEND_TOOLKIT_HOME}/include/external
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# ---- Host 侧目标 ----
# 编译 op_host/ 下的 Host 侧实现与 tiling 文件为共享库 libadd_custom_host.so
file(GLOB HOST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.cpp
)

add_library(add_custom_host SHARED ${HOST_SOURCES})
target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_TOOLKIT_HOME}/include
)
# 链接 CANN Host 侧库（按实际 toolkit 提供的库名调整）
target_link_libraries(add_custom_host PRIVATE
    ${ASCEND_TOOLKIT_HOME}/lib64/libascendcl.so
)

# ---- Kernel 侧目标 ----
# Kernel 侧由 build.sh 调用 Ascend C Kernel 编译器单独编译（CMake 仅声明源文件以便 IDE 索引）
file(GLOB KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom_kernel.cpp
)

add_library(add_custom_kernel OBJECT ${KERNEL_SOURCES})
target_include_directories(add_custom_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${ASCEND_TOOLKIT_HOME}/include
)
# Kernel 侧使用 Ascend C 专用编译器, 此处不产生可执行链接, 仅做语法检查占位。
# 实际编译命令见 build.sh 与 scripts/build_op.sh。

# ---- 安装规则（可选） ----
install(TARGETS add_custom_host
        LIBRARY DESTINATION lib/add_custom)
install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h
        DESTINATION include/add_custom)
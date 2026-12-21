# ==============================================================================
# add_custom 算子工程构建配置
# 说明：
#   - 本文件由 build.sh 调用（bash build.sh --cmake），也可手动执行 cmake 流程。
#   - 编译产物（.o / .so / .json）统一输出到工程根目录下的 build/ 目录，
#     交付目录本身保持干净（不含任何编译产物）。
#   - Kernel 侧使用 bisheng 编译器（Ascend C 前端）编译；Host 侧使用系统
#     c++ 编译器编译，依赖 CANN toolkit 的 ACL 头文件。
# ==============================================================================
cmake_minimum_required(VERSION 3.16.0)

project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------------------------------------------------------
# 环境变量与路径检查
# ------------------------------------------------------------------------------
if(NOT DEFINED ENV{ASCEND_TOOLKIT_HOME} AND NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(WARNING
        "未检测到环境变量 ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH，"
        "请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()

if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_TOOLKIT_HOME_DIR "$ENV{ASCEND_TOOLKIT_HOME}")
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_TOOLKIT_HOME_DIR "$ENV{ASCEND_HOME_PATH}")
endif()

# NPU SoC 版本，默认 910（dav-v220），可通过 -DSOC_VERSION=310p 覆盖
set(SOC_VERSION "910" CACHE STRING "NPU SoC 版本，如 910 / 310p / 910B")

set(KERNEL_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom_kernel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom_kernel.h")

set(HOST_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_host.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.cpp")

set(INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel"
    "${ASCEND_TOOLKIT_HOME_DIR}/include"
    "${ASCEND_TOOLKIT_HOME_DIR}/include/extern_include"
    "${ASCEND_TOOLKIT_HOME_DIR}/aarch64-linux/include"
    "${ASCEND_TOOLKIT_HOME_DIR}/aarch64-linux/lib64")

# 输出目录（build/ 下，不污染交付目录）
set(ADD_CUSTOM_OUTPUT_DIR "${CMAKE_BINARY_DIR}")

# ------------------------------------------------------------------------------
# 查找 bisheng（Ascend C 编译器）
# ------------------------------------------------------------------------------
find_program(BISHENG_COMPILER
    NAMES bisheng
    HINTS "${ASCEND_TOOLKIT_HOME_DIR}/compiler/ccec_compiler/bin"
          "${ASCEND_TOOLKIT_HOME_DIR}/compiler/bin"
    DOC "bisheng Ascend C 编译器")

if(BISHENG_COMPILER STREQUAL "BISHENG_COMPILER-NOTFOUND")
    message(WARNING "未找到 bisheng 编译器，Kernel 侧编译步骤将跳过（仅生成占位说明）。")
endif()

# ------------------------------------------------------------------------------
# Kernel 侧：Ascend C 源码编译为 .o
# ------------------------------------------------------------------------------
if(BISHENG_COMPILER STREQUAL "BISHENG_COMPILER-NOTFOUND")
    message(STATUS "跳过 Kernel 编译（bisheng 不可用）")
else()
    add_custom_command(
        OUTPUT  "${ADD_CUSTOM_OUTPUT_DIR}/add_custom_kernel.o"
        COMMAND "${BISHENG_COMPILER}"
                --npu-arch=dav-v220
                -O2
                -std=c++17
                -c "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom_kernel.cpp"
                -o "${ADD_CUSTOM_OUTPUT_DIR}/add_custom_kernel.o"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel"
                -I "${ASCEND_TOOLKIT_HOME_DIR}/include"
                -I "${ASCEND_TOOLKIT_HOME_DIR}/aarch64-linux/include"
        DEPENDS ${KERNEL_SOURCES}
        COMMENT "Compiling Ascend C kernel: add_custom_kernel.cpp -> add_custom_kernel.o")

    add_custom_target(kernel_objects ALL DEPENDS "${ADD_CUSTOM_OUTPUT_DIR}/add_custom_kernel.o")
endif()

# ------------------------------------------------------------------------------
# Host 侧：算子 Host 实现编译为共享库 libadd_custom_host.so
# ------------------------------------------------------------------------------
add_library(add_custom_host SHARED ${HOST_SOURCES})

target_include_directories(add_custom_host PRIVATE ${INCLUDE_DIRS})
target_link_directories(add_custom_host PRIVATE
    "${ASCEND_TOOLKIT_HOME_DIR}/aarch64-linux/lib64"
    "${ASCEND_TOOLKIT_HOME_DIR}/lib64")
target_link_libraries(add_custom_host PRIVATE
    ascendc
    acl_single_op
    stdc++)

set_target_properties(add_custom_host PROPERTIES
    OUTPUT_NAME "add_custom_host"
    LIBRARY_OUTPUT_DIRECTORY "${ADD_CUSTOM_OUTPUT_DIR}"
    POSITION_INDEPENDENT_CODE ON)

# ------------------------------------------------------------------------------
# 打包信息：生成算子元数据 json（编译期生成，供安装/调试使用）
# ------------------------------------------------------------------------------
file(WRITE "${ADD_CUSTOM_OUTPUT_DIR}/add_custom_op_meta.json"
"{\"op_type\":\"AddCustom\",\"op_impl\":\"AddCustomKernel\",\"input\":[\"x\",\"y\"],\"output\":[\"z\"],\"dtype\":\"float16\",\"format\":\"ND\",\"shape\":\"[N2,N1]\",\"formula\":\"z = x + y\"}\n")

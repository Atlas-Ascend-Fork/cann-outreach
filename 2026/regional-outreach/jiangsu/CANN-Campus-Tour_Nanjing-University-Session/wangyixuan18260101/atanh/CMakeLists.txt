# =============================================================================
# CMakeLists.txt —— Atanh 算子工程构建配置
#
# 编译目标：
#   1. optiling    —— Host 侧 tiling 动态库 liboptiling.so
#   2. atanh_kernel —— Kernel 侧目标文件 atanh.o（Ascend C 编译）
#
# 必需变量（由 build.sh 传入，手动构建时请自行指定）：
#   -DASCEND_CANN_PACKAGE_PATH=<CANN 软件包路径>   （或设置同名环境变量）
#   -DSOC_VERSION=<目标芯片>                       （默认 Ascend910B3）
#
# 手动构建示例：
#   cmake -DCMAKE_BUILD_TYPE=Release \
#         -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
#         -DSOC_VERSION=Ascend910B3 .
#   make -j
# =============================================================================
cmake_minimum_required(VERSION 3.10)
project(atanh CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CANN 软件包路径 ---------------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH AND DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_CANN_PACKAGE_PATH})
endif()
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR
        "未指定 CANN 软件包路径。"
        "请通过 -DASCEND_CANN_PACKAGE_PATH=<路径> 或环境变量 ASCEND_CANN_PACKAGE_PATH 指定。")
endif()
get_filename_component(ASCEND_CANN_PACKAGE_PATH "${ASCEND_CANN_PACKAGE_PATH}" ABSOLUTE)

# ---- 目标芯片 ----------------------------------------------------------------
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B3")
endif()
message(STATUS "CANN 软件包路径: ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "目标芯片: ${SOC_VERSION}")

# ---- 输出目录 ----------------------------------------------------------------
set(OP_TILING_LIB_DIR ${CMAKE_BINARY_DIR}/op_tiling/lib)
set(KERNEL_OUT_DIR    ${CMAKE_BINARY_DIR}/op_impl/ai_core/tbe/kernel/${SOC_VERSION})

# ---- Host 侧：liboptiling.so --------------------------------------------------
# 包含算子原型注册、shape/数据类型推导与 Tiling 实现（op_host/atanh.cpp）
add_library(optiling SHARED
    op_host/atanh.cpp
)
target_include_directories(optiling PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/ops/inc
    ${ASCEND_CANN_PACKAGE_PATH}/include
)
set_target_properties(optiling PROPERTIES
    OUTPUT_NAME optiling
    LIBRARY_OUTPUT_DIRECTORY ${OP_TILING_LIB_DIR}
)

# ---- Kernel 侧：atanh.o -------------------------------------------------------
# Ascend C Kernel 目标文件由 CANN 软件包自带的 AI Core 编译器（ccec_compiler）
# 针对指定 SoC 交叉编译生成
set(CCEC_COMPILER ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin/ccec_compiler)
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/atanh.cpp)
set(KERNEL_OBJ ${KERNEL_OUT_DIR}/atanh.o)

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${KERNEL_OUT_DIR}
    COMMAND ${CCEC_COMPILER}
            -std=c++17 -O2 -g
            --soc=${SOC_VERSION}
            -I ${ASCEND_CANN_PACKAGE_PATH}/ops/kernel/inc
            -o ${KERNEL_OBJ}
            ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC}
    COMMENT "编译 Atanh Kernel（Ascend C，${SOC_VERSION}）..."
    VERBATIM
)
add_custom_target(atanh_kernel DEPENDS ${KERNEL_OBJ})

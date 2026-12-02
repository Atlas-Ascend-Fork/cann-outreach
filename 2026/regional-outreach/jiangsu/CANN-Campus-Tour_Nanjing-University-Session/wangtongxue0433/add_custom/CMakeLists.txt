# =============================================================================
# add_custom 算子构建配置
#
# 构建内容:
#   1. Host 侧 tiling 共享库  -> build/libadd_custom_tiling.so
#   2. Kernel 侧 Ascend C 编译 -> build/kernel/add_custom.o
#
# 用法 (build.sh 已封装，亦可手动执行):
#   cmake <工程根目录> -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B
#   make
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# -----------------------------------------------------------------------------
# CANN 工具链路径 (来自环境变量 ASCEND_HOME_PATH，由 set_env.sh / build.sh 提供)
# -----------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
else()
    message(FATAL_ERROR
        "未设置环境变量 ASCEND_HOME_PATH，请先 source CANN 环境变量:\n"
        "  source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()

set(ASCEND_TOOLKIT_PATH "${ASCEND_HOME_PATH}/ascend-toolkit/latest")
set(CANN_INCLUDE_DIR    "${ASCEND_TOOLKIT_PATH}/include")
set(CANN_LIB_DIR        "${ASCEND_TOOLKIT_PATH}/lib64")
set(ASCENDC_COMPILER    "${ASCEND_TOOLKIT_PATH}/tools/ascendc/compiler")

# 芯片型号
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B")
endif()

message(STATUS "ASCEND_TOOLKIT_PATH = ${ASCEND_TOOLKIT_PATH}")
message(STATUS "SOC_VERSION         = ${SOC_VERSION}")

# -----------------------------------------------------------------------------
# 1. Host 侧 tiling 共享库 (libadd_custom_tiling.so)
# -----------------------------------------------------------------------------
add_library(add_custom_tiling SHARED
    op_host/add_custom_tiling.cpp
)
target_include_directories(add_custom_tiling PRIVATE
    ${CMAKE_SOURCE_DIR}/op_host
    ${CANN_INCLUDE_DIR}
)
target_link_directories(add_custom_tiling PRIVATE ${CANN_LIB_DIR})
target_link_libraries(add_custom_tiling PRIVATE opproto base)
set_target_properties(add_custom_tiling PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# -----------------------------------------------------------------------------
# 2. Kernel 侧 Ascend C 编译 (add_custom.o)
#    - 将 op_host 目录加入 include 路径，使 Kernel 可引用共用的 tiling_key.h
# -----------------------------------------------------------------------------
set(KERNEL_SRC     ${CMAKE_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(KERNEL_OUT_DIR ${CMAKE_BINARY_DIR}/kernel)

add_custom_target(add_custom_kernel ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${KERNEL_OUT_DIR}
    COMMAND ${ASCENDC_COMPILER}
        -I ${CMAKE_SOURCE_DIR}/op_host
        -I ${CANN_INCLUDE_DIR}
        --run_mode=standalone
        --cc_mode=kernel
        --save-temps
        -O2
        --soc_version=${SOC_VERSION}
        ${KERNEL_SRC}
    WORKING_DIRECTORY ${KERNEL_OUT_DIR}
    DEPENDS ${KERNEL_SRC} ${CMAKE_SOURCE_DIR}/op_host/tiling_key.h
    COMMENT "Compiling add_custom kernel (Ascend C) -> ${KERNEL_OUT_DIR}/add_custom.o"
)

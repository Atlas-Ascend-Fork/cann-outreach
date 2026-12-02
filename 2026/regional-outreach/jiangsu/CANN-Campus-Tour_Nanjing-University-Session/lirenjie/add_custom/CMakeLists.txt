# =============================================================================
# add_custom 算子 CMake 构建配置
#
# 构建产物 (输出到 ${CMAKE_BINARY_DIR}/output/):
#   1. libadd_custom_tiling.so  Host 侧 tiling 库 (op_host/)
#   2. add_custom.o             Kernel 目标文件 (op_kernel/, Ascend C 编译器编译)
#
# 使用方式 (推荐通过 build.sh 调用):
#   source /usr/local/Ascend/ascend-toolkit/latest/set_env.bash
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_NAME=ascend910b
#   cmake --build build -j
# =============================================================================
cmake_minimum_required(VERSION 3.13.4)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------ CANN 环境 ------------------------------------
# 优先读取环境变量 ASCEND_HOME_PATH, 未设置时使用默认安装路径
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

if(NOT EXISTS "${ASCEND_HOME_PATH}")
    message(FATAL_ERROR "CANN 安装目录不存在: ${ASCEND_HOME_PATH}, 请先 source set_env.bash 或设置 ASCEND_HOME_PATH")
endif()

# AI 处理器型号 (可选: ascend910b / ascend310p3 / ascend310b1, 按实际设备调整)
if(NOT DEFINED SOC_NAME)
    set(SOC_NAME "ascend910b")
endif()
message(STATUS "SOC_NAME = ${SOC_NAME}")

# 按 AI 处理器型号映射 bisheng 工具链目录
if(SOC_NAME STREQUAL "ascend910b")
    set(BISHENG_ARCH "ascend910b")
else()
    set(BISHENG_ARCH "ascend310p3")
endif()
set(BISHENG_COMPILER "${ASCEND_HOME_PATH}/tools/bisheng/${BISHENG_ARCH}/bisheng-c")

set(OP_NAME "add_custom")
set(OUTPUT_DIR "${CMAKE_BINARY_DIR}/output")
file(MAKE_DIRECTORY ${OUTPUT_DIR})

# --------------------------- op_host: tiling 库 ------------------------------
add_library(add_custom_tiling SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.cpp")
target_include_directories(add_custom_tiling PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set_target_properties(add_custom_tiling PROPERTIES
    PREFIX "lib"
    LIBRARY_OUTPUT_DIRECTORY "${OUTPUT_DIR}")

# --------------------------- op_kernel: Ascend C kernel ----------------------
# Ascend C kernel 使用 bisheng-c 编译器交叉编译为目标文件, 后续由
# 算子工具链 (msopbuild/ascendc 打包流程) 集成进算子库
set(KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${OP_NAME}.cpp")
set(KERNEL_TILING_H "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h")
set(KERNEL_OBJ "${OUTPUT_DIR}/${OP_NAME}.o")

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${OUTPUT_DIR}
    COMMAND ${BISHENG_COMPILER}
        --std=c++14
        -O2
        -mllvm -ascend-socov=${SOC_NAME}
        -mllvm -ascend-keep-function=false
        -I "${ASCEND_HOME_PATH}/include/kernel_operator"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
        ${KERNEL_SRC}
        -o ${KERNEL_OBJ}
    DEPENDS ${KERNEL_SRC} ${KERNEL_TILING_H}
    COMMENT "Compiling ${OP_NAME} kernel -> ${KERNEL_OBJ}"
    VERBATIM)

add_custom_target(${OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJ})

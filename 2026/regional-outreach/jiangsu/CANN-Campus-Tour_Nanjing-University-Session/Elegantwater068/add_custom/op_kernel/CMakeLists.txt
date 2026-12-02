# =============================================================================
# op_kernel 侧构建配置：编译 add_custom 算子 Kernel（生成 .o 目标文件）
# =============================================================================
cmake_minimum_required(VERSION 3.13)

# Kernel 需要引用 op_host/include 下共享的 tiling.h
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/include
    ${ASCEND_KERNEL_PATH}/kernel_operator/include
)

# 源文件
set(KERNEL_SRC_LIST
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cc
)

# 生成 Kernel 目标文件
add_library(add_custom_kernel OBJECT ${KERNEL_SRC_LIST})

# 指定目标 SoC（由顶层 CMake / build.sh 传入 ASCEND_SOC_NAME）
target_compile_options(add_custom_kernel PRIVATE
    -mllvm --ascend-soc=${ASCEND_SOC_NAME}
)

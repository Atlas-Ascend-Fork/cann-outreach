cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

# Bisheng 编译器（CANN 8.0 默认编译器）
set(CMAKE_CXX_COMPILER bisheng)

# CANN 工具包安装路径（请按实际安装位置修改）
set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")

# ---------------- 算子核函数（op_kernel，device 侧） ----------------
add_library(add_custom_opkernel SHARED op_kernel/add_custom.cpp)
target_compile_options(add_custom_opkernel PRIVATE
    --std=c++17
    --pu=DA_8000
    -DCONFIG_KERNEL
    -mllvm -unroll-threshold=1000
    -mllvm --unroll-allow-memory
)
target_include_directories(add_custom_opkernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_PATH}/include/kernel_operator
)

# ---------------- tiling 库（op_host，host 侧） ----------------
add_library(add_custom_tiling SHARED op_host/add_custom_tiling.cpp)
target_compile_options(add_custom_tiling PRIVATE
    --std=c++17
    -O2
)
target_include_directories(add_custom_tiling PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_PATH}/include
)

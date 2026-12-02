cmake_minimum_required(VERSION 3.14)
project(inplace_rsqrt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# ASCEND_CMAKE_DIR / ASCEND_CANN_PACKAGE_PATH 由 set_env.sh 提供
include(${ASCEND_CMAKE_DIR}/ascendc.cmake)

# Kernel 侧：编译为 fatbin（设备二进制）
ascendc_fatbin_library(inplace_rsqrt_kernel op_kernel/inplace_rsqrt.cpp)

# Host 侧：主程序 + Tiling 计算
add_executable(inplace_rsqrt
    op_host/inplace_rsqrt.cpp
    op_host/inplace_rsqrt_tiling.cpp
)

target_link_libraries(inplace_rsqrt PRIVATE
    inplace_rsqrt_kernel
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libacl_rt.so
)

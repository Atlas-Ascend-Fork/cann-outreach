cmake_minimum_required(VERSION 3.14)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# ASCEND_CMAKE_DIR / ASCEND_CANN_PACKAGE_PATH 由 set_env.sh 提供
include(${ASCEND_CMAKE_DIR}/ascendc.cmake)

# Kernel 侧：编译为 fatbin（设备二进制）
ascendc_fatbin_library(add_custom_kernel op_kernel/add_custom.cpp)

# Host 侧：主程序 + Tiling 计算
add_executable(add_custom
    op_host/add_custom.cpp
    op_host/add_custom_tiling.cpp
)

target_link_libraries(add_custom PRIVATE
    add_custom_kernel
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libacl_rt.so
)

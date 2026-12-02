cmake_minimum_required(VERSION 3.16)
project(gcd123)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 环境路径
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

# 头文件搜索路径
include_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# ---------- Host 侧: 编译为 libcust_op_master.so ----------
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_op_master SHARED ${OP_HOST_SRC})
target_compile_definitions(cust_op_master PRIVATE)
target_compile_options(cust_op_master PRIVATE -fvisibility=hidden)

# ---------- Kernel 侧: 通过 ai_core 编译为 cust_ai_kernels.o / .so ----------
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

if (OP_KERNEL_SRC)
    add_library(cust_ai_kernels SHARED ${OP_KERNEL_SRC})
    target_compile_options(cust_ai_kernels PRIVATE
        -x cce
        --cce-obj-type=rtc
        -std=c++17
        -mascii-c25
    )
    target_compile_definitions(cust_ai_kernels PRIVATE)
endif()

message(STATUS "Project gcd123 configured.")

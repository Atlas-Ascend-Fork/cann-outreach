cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# AI 处理器系列，需与 op_host/add_custom.cpp 中 AddConfig 的取值保持一致。
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
set(vendor_name "customize" CACHE STRING "Operator package vendor")

find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# Host 侧：原型注册 / Tiling 库，并生成 aclnn 单算子调用代码。
file(GLOB ops_srcs ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${autogen_aclnn_src})

file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

# Kernel 侧：Ascend C 核函数库。
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)

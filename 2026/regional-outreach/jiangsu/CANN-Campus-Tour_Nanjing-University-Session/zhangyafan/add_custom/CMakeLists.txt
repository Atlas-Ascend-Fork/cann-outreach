cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

# =====================================================================
# add_custom 算子工程构建配置
# 基于 CANN 软件包自带的算子工程 cmake modules（find_package(ASC ...)），
# 编译产物为算子 run 包（含 op_proto / op_tiling / aclnn / kernel 库）。
# =====================================================================

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH ${ASCEND_CANN_PACKAGE_PATH} CACHE STRING "CANN toolkit install path")

# 1、查找 CANN 软件包中的算子工程编译模块
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 2、设置编译产物形态：RUN 模式，产物安装到 build 目录
set(package_name "add_custom")
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 3、Host 侧：算子原型注册、Shape 推导、Tiling
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/op_host ops_srcs)

# 生成 aclnn 单算子调用代码与算子原型代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    JOIN_OP_DEF True
)

# 单算子调用库（aclnn）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE
    -fvisibility=hidden
)

# 算子原型库（入图场景）
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)
target_compile_options(cust_op_proto PRIVATE
    -fvisibility=hidden
)

# Tiling 库
npu_op_library(cust_optiling TILING
    ${ops_srcs}
)
target_compile_options(cust_optiling PRIVATE
    -fvisibility=hidden
)

# 4、Kernel 侧：Ascend C kernel 编译
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    KERNEL_FILE add_custom.cpp
)
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    TILING_LIBRARY cust_optiling
)

# 5、将所有库加入编译产物包
npu_op_package_add(${package_name}
    LIBRARY
        cust_opapi
        cust_op_proto
        cust_optiling
        ascendc_kernels
)

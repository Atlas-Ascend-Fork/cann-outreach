# ============================================================================
# Gcd123 Host 侧构建：
#   1. npu_op_code_gen  依据算子原型自动生成单算子 API（aclnn）调用代码；
#   2. cust_op_proto    算子原型库（GRAPH）；
#   3. cust_optiling    Tiling 库（TILING），供 op_kernel 编译引用；
#   4. cust_opapi       单算子 API 动态库（ACLNN）。
# ============================================================================
cmake_minimum_required(VERSION 3.19)

set(package_name ${CMAKE_PROJECT_NAME})
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    JOIN_OP_DEF True
)

# 算子原型库
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
)

# Tiling 库
npu_op_library(cust_optiling TILING
    ${ops_srcs}
)

# 单算子 API 库（aclnn 接口，源码由 npu_op_code_gen 自动生成）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/*.cpp)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

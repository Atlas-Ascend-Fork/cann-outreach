# Host 侧源码：算子原型注册、Shape/DataType 推导、Tiling 实现。
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 根据算子原型自动生成 aclnn API、op_proto 等中间代码。
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    JOIN_OP_DEF True
)

# aclnn 单算子调用 API 库：aclnnAddCustomGetWorkspaceSize / aclnnAddCustom。
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 图模式算子原型库。
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${group_proto_src}
    ${proto_src}
)

# Tiling 库，供 Kernel 二进制编译时链接。
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

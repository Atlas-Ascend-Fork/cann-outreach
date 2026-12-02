# op_host：Host 侧算子定义、Tiling 实现与 aclnn API 自动生成
set(ops_srcs ${CMAKE_CURRENT_SOURCE_DIR}/atanh.cpp)

# 由算子原型自动生成 aclnn 接口代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/*.cc)

# aclnn API 库
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE
    -fvisibility=hidden
)

# 算子原型（op_proto）库
file(GLOB group_proto_src ${ASCEND_AUTOGEN_PATH}/group_op_proto/*.cc)
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${group_proto_src} PROPERTIES GENERATED TRUE)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${group_proto_src}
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

# 打包
npu_op_package_add(${package_name}
    LIBRARY
    cust_optiling
    cust_opapi
    cust_op_proto
)

# add_custom Host 侧构建配置：
#   cust_optiling —— 原型、Shape 推导、Tiling 等 host 逻辑
#   cust_opapi    —— 由算子原型自动生成的 aclnn 单算子接口
#   cust_op_proto —— graph 模式所需算子原型库

if(EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
    set(OP_HOST_LIB_PATH "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
elseif(EXISTS "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
    set(OP_HOST_LIB_PATH "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
else()
    set(OP_HOST_LIB_PATH "$ENV{ASCEND_HOME_PATH}/host-libs")
endif()

set(HOST_OPS_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/add_custom_def.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/add_custom_infershape.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/add_custom_tiling.cpp"
)

set(HOST_INCLUDES
    "${OP_HOST_LIB_PATH}/include"
    "${OP_HOST_LIB_PATH}/asc/include/tiling"
    "${OP_HOST_LIB_PATH}/pkg_inc"
    "${OP_HOST_LIB_PATH}/pkg_inc/op_common"
    "${OP_HOST_LIB_PATH}/pkg_inc/base"
    "${OP_HOST_LIB_PATH}/pkg_inc/exe_graph"
    "${OP_HOST_LIB_PATH}/pkg_inc/graph"
)

# 根据算子原型生成注册代码和 aclnn 调用接口
npu_op_code_gen(
    SRC ${HOST_OPS_SRCS}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    COMPILE_OPTIONS
        -I${OP_HOST_LIB_PATH}/include
        -I${OP_HOST_LIB_PATH}/asc/include/tiling
        -I${OP_HOST_LIB_PATH}/pkg_inc
        -I${OP_HOST_LIB_PATH}/pkg_inc/op_common
        -I${OP_HOST_LIB_PATH}/pkg_inc/base
        -I${OP_HOST_LIB_PATH}/pkg_inc/exe_graph
        -I${OP_HOST_LIB_PATH}/pkg_inc/graph
)

npu_op_library(cust_optiling TILING
    ${HOST_OPS_SRCS}
)
target_include_directories(cust_optiling PRIVATE ${HOST_INCLUDES})

file(GLOB ACLNN_SRCS "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
set_source_files_properties(${ACLNN_SRCS} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${ACLNN_SRCS}
)
target_include_directories(cust_opapi PRIVATE
    ${HOST_INCLUDES}
    "${OP_HOST_LIB_PATH}/include/aclnn"
    "${OP_HOST_LIB_PATH}/asc/include"
    "${OP_HOST_LIB_PATH}/pkg_inc/aicpu"
)
target_compile_options(cust_opapi PRIVATE -UACLNN_WITH_BINARY)

file(GLOB PROTO_SRCS "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
set_source_files_properties(${PROTO_SRCS} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${HOST_OPS_SRCS}
    ${PROTO_SRCS}
)
target_include_directories(cust_op_proto PRIVATE ${HOST_INCLUDES})

npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_op_proto
        cust_opapi
)

set(relu_host_sources "${CMAKE_CURRENT_SOURCE_DIR}/relu.cpp")

npu_op_code_gen(
    SRC ${relu_host_sources}
    PACKAGE ${package_name}
    OUT_DIR "${ASCEND_AUTOGEN_PATH}"
)

file(GLOB relu_aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB relu_proto_sources "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
set_source_files_properties(${relu_aclnn_sources} ${relu_proto_sources}
    PROPERTIES GENERATED TRUE
)

npu_op_library(cust_opapi ACLNN ${relu_aclnn_sources})
npu_op_library(cust_optiling TILING ${relu_host_sources})
npu_op_library(cust_op_proto GRAPH ${relu_host_sources} ${relu_proto_sources})

npu_op_package_add(${package_name}
    LIBRARY cust_opapi cust_optiling cust_op_proto
)

set(host_sources "${CMAKE_CURRENT_SOURCE_DIR}/relu_host.cpp")
npu_op_code_gen(SRC ${host_sources} PACKAGE ${package_name} OUT_DIR "${ASCEND_AUTOGEN_PATH}")

file(GLOB aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB fallback_sources "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")

set_source_files_properties(${aclnn_sources} ${fallback_sources} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${aclnn_sources})
npu_op_library(cust_optiling TILING ${host_sources} ${fallback_sources})
npu_op_package_add(${package_name} LIBRARY cust_opapi cust_optiling)

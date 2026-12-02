if(EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
    set(OP_HOST_LIB_PATH "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
elseif(EXISTS "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
    set(OP_HOST_LIB_PATH "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
else()
    set(OP_HOST_LIB_PATH "$ENV{ASCEND_HOME_PATH}/host-libs")
endif()

file(GLOB host_ops_def_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/*_def.cpp"
)

file(GLOB host_ops_infershape_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/*_infershape.cpp"
)

file(GLOB host_ops_tiling_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/*_tiling.cpp"
)

set(host_ops_srcs
    ${host_ops_def_srcs}
    ${host_ops_infershape_srcs}
    ${host_ops_tiling_srcs}
)

npu_op_code_gen(
    SRC ${host_ops_srcs}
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
    ${host_ops_srcs}
)

target_include_directories(cust_optiling PRIVATE
    ${OP_HOST_LIB_PATH}/include
    ${OP_HOST_LIB_PATH}/asc/include/tiling
    ${OP_HOST_LIB_PATH}/pkg_inc
    ${OP_HOST_LIB_PATH}/pkg_inc/op_common
    ${OP_HOST_LIB_PATH}/pkg_inc/base
)

file(GLOB op_api_srcs "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")

npu_op_library(cust_opapi ACLNN
    ${op_api_srcs}
)

target_include_directories(cust_opapi PRIVATE
    ${OP_HOST_LIB_PATH}/include
    ${OP_HOST_LIB_PATH}/include/aclnn
    ${OP_HOST_LIB_PATH}/asc/include
    ${OP_HOST_LIB_PATH}/pkg_inc
    ${OP_HOST_LIB_PATH}/pkg_inc/op_common
    ${OP_HOST_LIB_PATH}/pkg_inc/base
    ${OP_HOST_LIB_PATH}/pkg_inc/aicpu
)

target_compile_options(cust_opapi PRIVATE -UACLNN_WITH_BINARY)

file(GLOB proto_src "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)

npu_op_library(cust_op_proto GRAPH
    ${host_ops_srcs}
    ${proto_src}
)

target_include_directories(cust_op_proto PRIVATE
    ${OP_HOST_LIB_PATH}/include
    ${OP_HOST_LIB_PATH}/asc/include/tiling
    ${OP_HOST_LIB_PATH}/pkg_inc
    ${OP_HOST_LIB_PATH}/pkg_inc/op_common
    ${OP_HOST_LIB_PATH}/pkg_inc/base
)

npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_op_proto
        cust_opapi
)

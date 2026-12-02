# op_host/CMakeLists.txt
# Build the add_custom host-side libraries (Tiling / operator proto / aclnn API)
# and add them to the operator package.

# All host-side sources in this directory (add_custom.cpp).
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1. Generate the aclnn invocation code and the operator proto definition code.
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 2. Compile the aclnn single-operator invocation library.
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# 3. Compile the operator proto library (required for graph insertion).
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# 4. Compile the Tiling library.
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# 5. Add the host-side libraries to the operator package.
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)

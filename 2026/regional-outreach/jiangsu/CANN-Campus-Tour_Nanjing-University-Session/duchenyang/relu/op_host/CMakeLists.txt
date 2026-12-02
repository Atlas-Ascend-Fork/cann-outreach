# Host 侧构建配置：Tiling 库、aclnn 单算子调用库、算子原型库
# 依赖顶层 CMakeLists.txt 中已创建的 ${package_name} 算子包

# Host 侧源码（参与代码生成与 Tiling/原型库编译）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1. 生成 aclnn 调用代码和原型定义代码（代码生成需在 kernel 源码声明之前完成）
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 2. 编译 aclnn 单算子调用库（默认库名 cust_opapi）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# 3. 编译算子原型库，用于入图场景（默认库名 cust_opsproto_rt2.0）
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# 4. 编译 Tiling 库（默认库名 cust_opmaster_rt2.0）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# 5. 将 Host 侧各库添加到算子包
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)

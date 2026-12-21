# Host 侧构建配置：原型/tiling 源码收集、aclnn 单算子调用代码生成与库编译

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 由 npu_op_code_gen 根据算子原型注册生成 aclnn_*.cpp 与 fallback_*.cpp
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 aclnn 单算子调用代码（op_api 库）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Host 侧 tiling / 原型注册代码（op_impl tiling 库）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

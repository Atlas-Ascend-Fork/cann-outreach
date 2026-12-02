# Host 侧构建：生成 aclnn 单算子调用代码并编译 Host 侧库
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 由算子原型注册代码自动生成 aclnn 调用代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 aclnn 单算子 API 库
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Tiling 库
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

# 将库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

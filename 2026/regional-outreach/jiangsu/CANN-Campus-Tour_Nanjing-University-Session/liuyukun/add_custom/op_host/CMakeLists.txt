# Host 侧构建：生成 aclnn 单算子调用代码，并编译 Host 侧库

# 收集 op_host 下的算子源码（add_custom.cpp）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 基于算子源码自动生成单算子 API（aclnn）代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译单算子 API 动态库（libcust_opapi.so）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Tiling 动态库（cust_optiling）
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

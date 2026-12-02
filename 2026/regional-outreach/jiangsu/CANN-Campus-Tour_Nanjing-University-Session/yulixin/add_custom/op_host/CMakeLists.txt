# add_custom 算子 —— Host 侧构建配置
#
# 1. npu_op_code_gen  基于算子源码生成 aclnn 单算子调用代码及 Tiling 辅助代码；
# 2. npu_op_library   生成 aclnn 调用库 cust_opapi 与 Tiling 库 cust_optiling；
# 3. npu_op_package_add 将上述库加入算子包。

# Host 侧源码（算子原型注册、InferShape/InferDataType、Tiling 函数）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 执行代码生成
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# aclnn 单算子调用库（默认库名 cust_opapi，即 libcust_opapi.so）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# Tiling 库（默认库名 cust_opmaster_rt2.0）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

# 将 Host 侧库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

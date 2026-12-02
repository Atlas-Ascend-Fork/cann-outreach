# =============================================================================
# add_custom 算子 Host 侧构建配置
#
# 流程:
#   1. npu_op_code_gen:  基于 Host 源码生成 aclnn 单算子调用代码 (aclnn_*.cpp)
#   2. npu_op_library:   编译 aclnn 调用库 libcust_opapi.so 与
#                        Tiling 库 libcust_opmaster_rt2.0.so
#   3. npu_op_package_add: 将 Host 侧库加入算子包
# =============================================================================

# 收集 Host 侧源码 (add_custom.cpp)
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# aclnn 单算子调用库 libcust_opapi.so (含自动生成的 aclnn_add_custom.cpp)
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# Tiling 库 libcust_opmaster_rt2.0.so (Host 侧 Tiling 实现 + 自动生成的 fallback 代码)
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

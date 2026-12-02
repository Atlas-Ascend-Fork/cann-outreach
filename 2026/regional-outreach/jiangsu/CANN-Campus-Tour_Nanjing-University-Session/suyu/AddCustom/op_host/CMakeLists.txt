# Host 侧构建：生成 aclnn 调用代码，编译 Tiling 动态库与单算子 API 动态库
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 由算子原型自动生成的 aclnn 单算子调用代码 -> libcust_opapi.so
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# Tiling 实现 + 生成的 fallback 代码 -> Tiling 动态库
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

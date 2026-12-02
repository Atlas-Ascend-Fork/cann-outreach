# ============================================================================
# Host 侧构建：生成 aclnn 单算子 API 代码并编译 Host 侧动态库
# ============================================================================
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 根据 Host 侧实现自动生成 aclnn 调用代码（aclnn_*.h / aclnn_*.cpp）
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
# 编译 aclnn 单算子 API 动态库 libcust_opapi.so
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
# 编译 Tiling 动态库（原型注册 + Tiling 实现）
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

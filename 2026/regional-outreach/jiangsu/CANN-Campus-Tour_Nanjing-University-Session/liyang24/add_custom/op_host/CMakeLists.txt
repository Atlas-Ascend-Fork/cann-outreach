# =============================================================================
# add_custom —— Host 侧构建配置
# 由算子注册代码生成 aclnn 接口代码，并编译 Host 侧库（Tiling 库 + aclnn 接口库）
# =============================================================================

# 收集 Host 侧源文件（仅 .cpp）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 生成 aclnn 接口代码（头文件与 .cpp）
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译生成的 aclnn 接口库
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Tiling 库（Host 侧 TilingFunc 实现）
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

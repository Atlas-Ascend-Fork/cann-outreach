# =============================================================================
# op_host/CMakeLists.txt —— Host 侧构建
#
# 依赖：顶层 CMakeLists.txt 已 find_package(ASC REQUIRED) 并定义
#       npu_op_package / vendor_name / ASCEND_AUTOGEN_PATH。
# =============================================================================

# 收集 op_host 下的源文件（add_custom.cpp：Tiling + InferShape/InferDataType + OpDef 注册）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 生成 aclnn 单算子调用代码、入图所需的原型定义代码等
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 aclnn 单算子调用库（cust_opapi）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Tiling 相关库（cust_optiling）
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

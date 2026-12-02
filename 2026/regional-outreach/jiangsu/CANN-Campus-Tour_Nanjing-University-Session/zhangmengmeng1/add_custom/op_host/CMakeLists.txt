# =============================================================
# add_custom 算子 - Host侧构建配置
# 生成 aclnn 单算子调用代码，并编译Host侧库
# （Tiling动态库 cust_optiling + aclnn动态库 cust_opapi）
# =============================================================

# Host侧源码（算子原型注册、shape/类型推导、Tiling实现）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 生成 aclnn 调用代码（aclnn_add_custom.h / aclnn_add_custom.cpp）与 fallback 代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 aclnn 动态库（cust_opapi）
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

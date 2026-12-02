# =============================================================================
# add_custom 算子 - op_host CMakeLists.txt
# 生成 aclnn 单算子调用代码，并编译 Host 侧库（原型注册 + Tiling）。
# =============================================================================

# 收集 Host 侧源码（add_custom.cpp）。
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 生成 aclnn 单算子调用代码及算子入图所需的原型定义代码。
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 aclnn 单算子调用库。
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Tiling 库（Tiling 函数 + 自动生成的 fallback 代码）。
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

# 将 Host 侧库加入算子包。
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

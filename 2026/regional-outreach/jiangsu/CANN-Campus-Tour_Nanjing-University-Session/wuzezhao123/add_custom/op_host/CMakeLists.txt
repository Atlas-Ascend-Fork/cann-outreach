# =============================================================================
# add_custom 算子 Host 侧构建配置：
#   1. npu_op_code_gen:  根据算子原型注册自动生成 aclnn 调用代码
#   2. npu_op_library(ACLNN):  编译单算子 API 动态库 libcust_opapi.so
#   3. npu_op_library(TILING): 编译 Tiling 动态库 libcust_optiling.so
# =============================================================================

# Host 侧源码
set(ops_srcs ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp)

# 生成 aclnn 单算子调用代码（aclnn_add_custom.h / aclnn_add_custom.cpp）
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译单算子 API（aclnn）动态库
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Tiling 动态库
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

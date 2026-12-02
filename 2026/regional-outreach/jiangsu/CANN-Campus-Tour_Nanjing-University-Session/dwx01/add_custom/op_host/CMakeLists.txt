# =============================================================================
# add_custom 算子 Host 侧构建配置
#
# 步骤：
#   1. npu_op_code_gen   ：基于 add_custom.cpp 中的算子原型注册，生成 aclnn
#                          单算子调用代码（头文件 + 源文件）；
#   2. npu_op_library ACLNN  ：编译单算子 API 库 cust_opapi
#                          （生成 libcust_opapi.so 与 aclnn_add_custom.h）；
#   3. npu_op_library TILING ：编译 Host Tiling 库 cust_optiling
#                          （生成 libcust_optiling.so）。
# =============================================================================

# 当前目录下所有 .cpp 文件（即 add_custom.cpp）为算子 Host 实现源码
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1. 生成单算子 API 代码（生成目录位于 ${ASCEND_AUTOGEN_PATH}）
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 2. 编译 aclnn 单算子 API 库（cust_opapi）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 3. 编译 Host Tiling 库（cust_optiling）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

# 将上述库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

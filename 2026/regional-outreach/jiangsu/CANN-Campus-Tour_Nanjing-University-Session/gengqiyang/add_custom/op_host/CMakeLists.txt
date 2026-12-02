# =============================================================================
# add_custom 算子工程 —— op_host 侧 CMakeLists.txt
#
# 功能：
#   1. npu_op_code_gen 生成 aclnn 单算子调用代码（aclnn_add_custom.h/.cpp）
#      与入图所需的原型定义代码；
#   2. npu_op_library 编译 aclnn 单算子调用库（cust_opapi）与 Tiling 库（cust_optiling）；
#   3. npu_op_package_add 将 Host 侧库加入算子包。
# =============================================================================
# 收集 op_host 下所有 Host 侧源码（add_custom.cpp）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1. 生成 aclnn 调用代码和原型定义代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 2. 编译 aclnn 单算子调用库
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# 3. 编译 Tiling 库
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# 4. 添加 Host 侧库到算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

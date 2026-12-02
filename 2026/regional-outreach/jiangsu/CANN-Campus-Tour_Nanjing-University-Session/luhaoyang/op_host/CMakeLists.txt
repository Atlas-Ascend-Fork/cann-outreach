# =============================================================================
# Host 侧构建配置
#
# 1. npu_op_code_gen  根据 ops 命名空间中的算子原型注册，生成 aclnn 单算子调用
#                     代码、fallback 代码等（输出到 ${ASCEND_AUTOGEN_PATH}）
# 2. npu_op_library   编译 Host 侧库:
#      cust_opapi    —— aclnn 单算子调用库（供测试/应用程序调用）
#      cust_optiling —— Tiling 库（含 Tiling 实现与 fallback）
# 3. npu_op_package_add  将上述库加入算子包
# =============================================================================

# 收集当前目录下全部 Host 侧源文件
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1. 生成 aclnn 单算子调用代码、原型定义代码、fallback 代码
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

# 3. 编译 Tiling 库（本目录下的 add_custom.cpp 中 optiling::TilingFunc 即 Tiling 实现）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# 4. 添加 Host 侧库至算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

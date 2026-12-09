# atanh 算子 Host 侧构建文件
# 生成 aclnn 单算子 API 库（cust_opapi）与 Tiling 库（cust_optiling）

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 根据算子原型（OpDef 注册）生成 aclnn 单算子调用代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 Host 侧单算子 API 动态库（libcust_opapi.so，配套 aclnn 头文件）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Host 侧 Tiling 动态库（libcust_optiling.so）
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

# op_host 侧构建文件：生成 aclnn 调用代码并编译 Host 侧库

# 收集 Host 侧源码（add_custom.cpp 等）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 基于算子原型定义自动生成单算子 API（aclnn）调用代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译自动生成的 aclnn 调用代码，生成单算子 API 动态库 libcust_opapi.so
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Host 侧 Tiling 实现 + 自动生成的 fallback 代码，生成 Tiling 动态库 liboptiling.so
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

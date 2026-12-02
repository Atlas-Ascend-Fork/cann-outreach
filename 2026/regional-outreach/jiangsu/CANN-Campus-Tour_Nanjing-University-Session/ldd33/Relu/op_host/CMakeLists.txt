# Host侧构建文件：生成aclnn单算子调用代码，编译Host侧库

# Host侧源码（算子原型注册、shape/数据类型推导、Tiling实现）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1. 生成aclnn单算子调用代码（aclnn_relu.h / aclnn_relu.cpp）及fallback代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 2. 编译aclnn单算子调用库（cust_opapi）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 3. 编译Tiling库（cust_optiling）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

# 4. 添加Host侧库到算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

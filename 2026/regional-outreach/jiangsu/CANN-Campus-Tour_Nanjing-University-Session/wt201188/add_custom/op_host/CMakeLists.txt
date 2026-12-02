# op_host 侧构建配置
#
# 功能：
#   1. 根据 Host 侧算子实现（add_custom.cpp）自动生成 aclnn 单算子 API 代码
#   2. 编译 aclnn 实现，链接 Kernel 库，生成单算子 API 动态库 cust_opapi
#   3. 编译 Tiling 实现与算子原型注册，生成 Tiling 动态库 cust_optiling

# Host 侧算子实现源码
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 根据 Host 侧实现自动生成 aclnn 接口（aclnn_*.h / aclnn_*.cpp）与 fallback 代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 单算子 API 动态库（libcust_opapi.so）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# Tiling 动态库（Tiling 实现 + 算子原型注册）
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

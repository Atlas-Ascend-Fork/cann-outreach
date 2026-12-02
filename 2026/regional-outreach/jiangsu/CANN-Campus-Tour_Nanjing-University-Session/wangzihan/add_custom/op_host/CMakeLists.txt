# Host 侧构建文件：生成 aclnn 调用代码并编译 Host 侧库
# 依赖 CANN 软件包提供的 npu_op_* CMake 接口（find_package(ASC REQUIRED) 之后可用）

# 收集 op_host 目录下全部源文件（即 add_custom.cpp）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 根据算子原型注册代码自动生成 aclnn 调用代码与 fallback 代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 aclnn 单算子调用接口库（cust_opapi）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Host 侧 Tiling 库（cust_optiling）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

# 将 Host 侧库打包进算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)

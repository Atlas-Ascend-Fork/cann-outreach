# AddCustom 算子 Host 侧构建文件
#
# 职责：
#  - 编译 Host 侧 Tiling 实现与算子原型注册代码
#  - 生成 aclnn 单算子调用代码（由 npu_op_code_gen 自动完成）
#  - 打包为算子库供 Kernel 侧与框架调用

# 收集当前目录下所有源文件
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 生成 aclnn 调用代码与算子注册信息
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译自动生成的 aclnn 接口代码
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Host 侧 Tiling 与原型注册代码
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)

# 将 Host 侧库添加到算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
)
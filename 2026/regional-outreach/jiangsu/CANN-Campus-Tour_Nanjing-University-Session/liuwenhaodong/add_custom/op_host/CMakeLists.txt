# =============================================================================
# op_host 侧构建配置
#
# 1. npu_op_code_gen：基于 Host 侧算子实现（op_host/*.cpp）自动生成
#    aclnn 单算子 API 调用代码（aclnn_*.h / aclnn_*.cpp）
#    以及 Tiling 兜底文件（fallback_*.cpp）。
# 2. npu_op_library(cust_opapi ACLNN ...)：编译 aclnn 调用实现，
#    生成单算子 API 动态库 libcust_opapi.so。
# 3. npu_op_library(cust_optiling TILING ...)：编译 Tiling 实现与算子原型定义，
#    生成 Tiling 动态库（libcust_opmaster_rt2.0.so / liboptiling.so）。
# =============================================================================

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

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

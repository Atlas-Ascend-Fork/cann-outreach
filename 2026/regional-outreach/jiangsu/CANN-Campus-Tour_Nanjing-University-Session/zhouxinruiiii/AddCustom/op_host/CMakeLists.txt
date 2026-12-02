# ---------------------------------------------------------------------------
# Host 侧构建文件：生成 aclnn 单算子调用代码，并编译 Host 侧库。
# npu_op_* 系列接口由 CANN 以 CMake modules 形式提供（见顶层 find_package(ASC)）。
# ---------------------------------------------------------------------------

# 收集 Host 侧源码
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 代码生成：根据 OpDef 注册信息生成 aclnn 单算子 API 与 fallback 代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 编译 aclnn 单算子 API 库（cust_opapi）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 编译 Tiling 库（cust_optiling）：Host 侧 Tiling 函数 + 自动生成的 fallback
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

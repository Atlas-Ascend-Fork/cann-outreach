# ===========================================================================
# AddCustom 算子工程 —— Host 侧 CMake 配置
#
# 使用 CANN 软件包提供的 npu_op_* 系列 CMake 接口（见 CANN 文档
# “Operator Project Build Extension / 算子工程编译扩展”）：
#   1. npu_op_code_gen    : 生成 aclnn 单算子调用代码与入图原型定义代码
#   2. npu_op_library     : 分别编译 aclnn 调用库 / 入图原型库 / Tiling 库
#   3. npu_op_package_add : 将 Host 侧产物加入算子包
# ===========================================================================

# 收集 op_host 目录下的 Host 侧源文件（add_custom.cpp）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# ---------------------------------------------------------------------------
# 1. 生成 aclnn 单算子调用代码 与 入图所需的原型定义代码
# ---------------------------------------------------------------------------
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    COMPILE_OPTIONS -g
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# ---------------------------------------------------------------------------
# 2. 编译 aclnn 单算子调用库（单算子调用场景使用）
# ---------------------------------------------------------------------------
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${autogen_aclnn_src})
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# ---------------------------------------------------------------------------
# 3. 编译算子入图原型库（入图场景使用）
# ---------------------------------------------------------------------------
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH ${ops_srcs} ${proto_src})
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# ---------------------------------------------------------------------------
# 4. 编译 Tiling 库
# ---------------------------------------------------------------------------
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING ${ops_srcs} ${fallback_src})
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# ---------------------------------------------------------------------------
# 5. 将 Host 侧各库加入算子包
# ---------------------------------------------------------------------------
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)

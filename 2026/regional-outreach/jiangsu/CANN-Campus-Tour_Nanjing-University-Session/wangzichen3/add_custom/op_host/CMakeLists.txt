# =============================================================================
# add_custom 算子 Host 侧 CMakeLists.txt
#
# 编译内容：
#   1. cust_opapi   : aclnn 单算子调用库（libcust_opapi.so，含自动生成的 aclnn_*.cpp）
#   2. cust_op_proto: 算子入图原型库（libcust_op_proto.so，含自动生成的 op_proto.cc）
#   3. cust_optiling: Tiling 库（liboptiling.so，含 Tiling 实现与自动生成的 fallback_*.cpp）
# =============================================================================

# Host 侧实现文件集合（算子原型注册、Shape 推导、Tiling 实现）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# -----------------------------------------------------------------------------
# 1. 生成 aclnn 单算子调用代码和入图所需的原型定义代码
#    （执行后在 ${ASCEND_AUTOGEN_PATH} 下生成 aclnn_*.cpp / op_proto.cc / fallback_*.cpp）
# -----------------------------------------------------------------------------
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# -----------------------------------------------------------------------------
# 2. 编译 aclnn 单算子调用库
# -----------------------------------------------------------------------------
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# -----------------------------------------------------------------------------
# 3. 编译算子入图所需的算子原型库
#    （原型库同时依赖 Host 侧源文件和自动生成的 op_proto 代码）
# -----------------------------------------------------------------------------
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# -----------------------------------------------------------------------------
# 4. 编译 Tiling 库
#    （Tiling 实现位于 Host 侧源文件中，fallback_*.cpp 为自动生成的辅助代码）
# -----------------------------------------------------------------------------
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# -----------------------------------------------------------------------------
# 5. 将 Host 侧库加入算子包
# -----------------------------------------------------------------------------
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)

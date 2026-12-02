# =============================================================================
# add_custom 算子 —— Host 侧构建配置
#
# 由顶层 CMakeLists.txt 经 add_subdirectory(op_host) 加载。
# 依赖 find_package(ASC) 提供的 npu_op_* CMake 接口（CANN 软件包提供）。
# 变量 ${vendor_name} 由顶层 CMakeLists.txt 定义（CACHE，全局可见）。
# =============================================================================

# 收集 Host 侧源码（add_custom.cpp：原型注册 + TilingFunc + 推导函数）
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# 1. 代码生成：生成 aclnn 单算子调用代码、入图原型定义代码、Tiling fallback 代码
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 2. 编译 aclnn 单算子调用库（cust_opapi）
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# 3. 编译算子原型库（cust_op_proto，用于入图）
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# 4. 编译 Tiling 库（cust_optiling，Kernel 构建时依赖）
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# 5. 将 Host 侧各库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)

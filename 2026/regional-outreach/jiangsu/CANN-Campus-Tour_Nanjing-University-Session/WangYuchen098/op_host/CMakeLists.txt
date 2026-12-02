# ============================================================================
# Host 侧构建规则：算子原型（OpDef）/ 形状推导 / Tiling
# ----------------------------------------------------------------------------
# 同一份源码分别编进两个库：
#   cust_optiling   编译期定义 OP_TILING_LIB，产出 Tiling 库（cust_opmaster_rt2.0.so）
#   cust_op_proto   编译期定义 OP_PROTO_LIB，产出算子原型库（libcust_opsproto_rt2.0.so）
# ============================================================================

# CANN 头文件按 CPU 架构分目录（aarch64-linux / x86_64-linux）
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(ASCEND_PKG_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
else()
    set(ASCEND_PKG_DIR "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
endif()

set(host_ops_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_tiling.cpp
)

set(HOST_OPS_INCLUDE_DIRS
    ${ASCEND_PKG_DIR}/include
    ${ASCEND_PKG_DIR}/asc/include/tiling
    ${ASCEND_PKG_DIR}/pkg_inc
    ${ASCEND_PKG_DIR}/pkg_inc/op_common
    ${ASCEND_PKG_DIR}/pkg_inc/base
    ${ASCEND_PKG_DIR}/pkg_inc/exe_graph
    ${ASCEND_PKG_DIR}/pkg_inc/graph
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
)

# npu_op_code_gen 的 COMPILE_OPTIONS 收的是编译选项，头文件目录要带 -I 前缀
set(HOST_OPS_INCLUDE_FLAGS "")
foreach(inc_dir ${HOST_OPS_INCLUDE_DIRS})
    list(APPEND HOST_OPS_INCLUDE_FLAGS "-I${inc_dir}")
endforeach()

# ---------------------------------------------------------------------------
# 1) 由算子原型自动生成 op_proto.cc / op_proto.h 等胶水代码
# ---------------------------------------------------------------------------
npu_op_code_gen(
    SRC ${host_ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    COMPILE_OPTIONS
        ${HOST_OPS_INCLUDE_FLAGS}
)

set(SECURE_COMPILE_OPTIONS -fPIC -fstack-protector-all)
set(SECURE_LINK_OPTIONS -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)

# ---------------------------------------------------------------------------
# 2) Tiling 库
# ---------------------------------------------------------------------------
npu_op_library(cust_optiling TILING
    ${host_ops_srcs}
)

target_include_directories(cust_optiling PRIVATE ${HOST_OPS_INCLUDE_DIRS})
target_compile_options(cust_optiling PRIVATE ${SECURE_COMPILE_OPTIONS})
target_link_options(cust_optiling PRIVATE ${SECURE_LINK_OPTIONS})

# ---------------------------------------------------------------------------
# 3) 算子原型库（依赖自动生成的 op_proto.cc）
# ---------------------------------------------------------------------------
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
if(proto_src)
    set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
else()
    message(WARNING "op_proto.cc 未生成，算子原型库将只包含手写源码")
endif()

npu_op_library(cust_op_proto GRAPH
    ${host_ops_srcs}
    ${proto_src}
)

target_include_directories(cust_op_proto PRIVATE ${HOST_OPS_INCLUDE_DIRS})
target_compile_options(cust_op_proto PRIVATE ${SECURE_COMPILE_OPTIONS})
target_link_options(cust_op_proto PRIVATE ${SECURE_LINK_OPTIONS})

# ---------------------------------------------------------------------------
# 4) 加入算子包
# ---------------------------------------------------------------------------
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_op_proto
)

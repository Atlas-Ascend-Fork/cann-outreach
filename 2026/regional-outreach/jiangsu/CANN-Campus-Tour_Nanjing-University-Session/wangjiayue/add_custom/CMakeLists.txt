# ============================================================================
# add_custom 算子工程构建配置
# 使用 CANN 软件包内置的算子工程 CMake 模块（find_package(ASC REQUIRED)），
# 依次构建：aclnn 单算子调用库 / 图模式原型库 / tiling 库 / NPU kernel 库，
# 最终打包为 .run 自安装算子包。
# ============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(add_custom LANGUAGES CXX)

# ---------------------------------------------------------------------------
# 可配置项（可通过 cmake -D 覆盖）
# ---------------------------------------------------------------------------
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
        CACHE STRING "CANN 软件包安装路径")
endif()

if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1" CACHE STRING "算子目标 SoC 型号，如 Ascend910B1、Ascend310P3")
endif()

# ---------------------------------------------------------------------------
# 1. 使用 find_package 搜索 CANN 软件包内的算子工程构建库
# ---------------------------------------------------------------------------
find_package(ASC REQUIRED HINTS
    ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

set(package_name add_custom)

# ---------------------------------------------------------------------------
# 2. 设置算子工程构建产物形态：RUN = .run 自安装包
# ---------------------------------------------------------------------------
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# ---------------------------------------------------------------------------
# 3. op_host：生成 aclnn 调用代码，并构建原型 / tiling 库
# ---------------------------------------------------------------------------
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/op_host ops_srcs)

# 生成 aclnn 单算子调用代码、图模式原型代码等
npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# aclnn 单算子调用库
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)
target_compile_options(cust_opapi PRIVATE
    -fvisibility=hidden
)

# 图模式算子原型库
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)
target_compile_options(cust_op_proto PRIVATE
    -fvisibility=hidden
)

# tiling 库
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
target_compile_options(cust_optiling PRIVATE
    -fvisibility=hidden
)

npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)

# ---------------------------------------------------------------------------
# 4. op_kernel：构建 NPU kernel 库
# ---------------------------------------------------------------------------
npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g)

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom            # 算子类型（与 Host 侧注册的算子名对应）
    KERNEL_DIR ./                # kernel 源文件相对 SRC_BASE 的目录
    COMPUTE_UNIT ${SOC_VERSION}  # 目标算力型号
    KERNEL_FILE add_custom.cpp   # kernel 实现文件名
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling # kernel 依赖的 tiling 库
)

npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)

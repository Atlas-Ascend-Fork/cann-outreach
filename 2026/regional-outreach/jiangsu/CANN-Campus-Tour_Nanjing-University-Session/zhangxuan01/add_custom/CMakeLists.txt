# =============================================================================
# add_custom 算子工程 - 顶层构建配置
#
# 基于 CANN 软件包自带的算子工程编译框架（ASC CMake modules，npu_op_* 接口）：
#   1. find_package(ASC)                   : 加载 Host / Kernel 两侧的编译能力；
#   2. npu_op_code_gen                     : 由算子原型生成 aclnn 调用代码与 op_proto；
#   3. npu_op_library(ACLNN / GRAPH / TILING) : 生成三类 Host 侧库；
#   4. npu_op_kernel_sources / _library    : 按目标芯片编译 Ascend C Kernel；
#   5. npu_op_package(TYPE RUN)            : 汇总为可部署的算子 run 包。
#
# 用法（一般由 build.sh 调用）：
#   cmake -S . -B build \
#         -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
#         -DASCEND_COMPUTE_UNIT=ascend910b
#   cmake --build build --parallel 8
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(add_custom CXX)

# -----------------------------------------------------------------------------
# 一、可配置参数
# -----------------------------------------------------------------------------
# CANN Toolkit 安装路径：可由 -DASCEND_CANN_PACKAGE_PATH=... 覆盖。
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
    CACHE STRING "CANN Toolkit 安装路径")

# 目标 AI 处理器系列：优先 ASCEND_COMPUTE_UNIT，其次兼容 ASCEND_SOC_SERIES。
# 取值需与 op_host/add_custom.cpp 中 AICore().AddConfig(...) 保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    if(DEFINED ASCEND_SOC_SERIES AND NOT ASCEND_SOC_SERIES STREQUAL "")
        string(TOLOWER "${ASCEND_SOC_SERIES}" ASCEND_COMPUTE_UNIT)
    else()
        set(ASCEND_COMPUTE_UNIT "ascend910b")
    endif()
endif()
set(ASCEND_COMPUTE_UNIT "${ASCEND_COMPUTE_UNIT}"
    CACHE STRING "目标 AI 处理器系列（如 ascend910b / ascend310p）")

# 算子包名称（同时作为 vendor 包名）。
set(package_name "add_custom")

# -----------------------------------------------------------------------------
# 二、加载 CANN 的算子工程编译模块
# -----------------------------------------------------------------------------
set(ASCEND_KERNEL_CMAKE_PATH
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
if(NOT EXISTS "${ASCEND_KERNEL_CMAKE_PATH}")
    message(FATAL_ERROR
        "CANN 安装路径不正确：${ASCEND_CANN_PACKAGE_PATH}\n"
        "缺少目录 ${ASCEND_KERNEL_CMAKE_PATH}，请用 -DASCEND_CANN_PACKAGE_PATH=<正确路径> 指定。")
endif()
find_package(ASC REQUIRED HINTS ${ASCEND_KERNEL_CMAKE_PATH})

# 生成代码（aclnn_*.cpp / op_proto.cc）的输出目录，未定义时给出默认值。
if(NOT DEFINED ASCEND_AUTOGEN_PATH)
    set(ASCEND_AUTOGEN_PATH ${CMAKE_BINARY_DIR}/autogen)
endif()
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})

message(STATUS "CANN 安装路径    : ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "目标芯片         : ${ASCEND_COMPUTE_UNIT}")
message(STATUS "生成代码目录     : ${ASCEND_AUTOGEN_PATH}")

# -----------------------------------------------------------------------------
# 三、声明算子包（RUN 模式：生成可安装部署的算子 run 包）
# -----------------------------------------------------------------------------
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# -----------------------------------------------------------------------------
# 四、Host 侧源码
#   add_custom.cpp       : 算子原型注册 + InferShape / InferDataType + TilingFunc
#   add_custom_tiling.h  : Host / Kernel 共享的 Tiling 数据结构
# -----------------------------------------------------------------------------
set(ADD_CUSTOM_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp)

# op_host 目录加入头文件搜索路径，保证 Host 与 Kernel 两侧都能解析 tiling 头文件。
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/op_host)

# 由算子原型生成 aclnn 单算子调用代码与 op_proto 代码。
npu_op_code_gen(
    SRC ${ADD_CUSTOM_HOST_SRC}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    JOIN_OP_DEF True
)

# 4.1 aclnn 单算子调用库（单算子 API 调用方式）
file(GLOB ADD_CUSTOM_ACLNN_SRC ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${ADD_CUSTOM_ACLNN_SRC} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${ADD_CUSTOM_ACLNN_SRC})
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

# 4.2 算子原型库（图模式 / IR 场景）
file(GLOB ADD_CUSTOM_PROTO_SRC ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${ADD_CUSTOM_PROTO_SRC} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ADD_CUSTOM_HOST_SRC}
    ${ADD_CUSTOM_PROTO_SRC}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# 4.3 Tiling 库（运行时计算调度参数，供 Kernel 侧链接）
npu_op_library(cust_optiling TILING ${ADD_CUSTOM_HOST_SRC})
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

# -----------------------------------------------------------------------------
# 五、Kernel 侧（Ascend C）
#   算子类型 AddCustom，入口函数 add_custom，源码位于 op_kernel/add_custom.cpp。
# -----------------------------------------------------------------------------
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# -----------------------------------------------------------------------------
# 六、汇总到算子包
# -----------------------------------------------------------------------------
npu_op_package_add(${package_name}
    LIBRARY
        cust_opapi
        cust_op_proto
        cust_optiling
        ascendc_kernels
)

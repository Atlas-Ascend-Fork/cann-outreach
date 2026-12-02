# ==========================================================
# atanh 自定义算子工程构建配置
#
# 使用 CANN 软件包内置的算子工程 CMake 模块
# （npu_op_package / npu_op_code_gen / npu_op_library 等），
# 与 msopgen 生成的简易算子工程保持一致的构建方式。
# ==========================================================
cmake_minimum_required(VERSION 3.16.0)
project(atanh)

# CANN 软件包路径：优先取 -D 参数，其次取环境变量
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
    endif()
endif()

# 目标芯片型号：优先取 -D 参数，其次取环境变量，默认 Ascend910B4
if(NOT DEFINED SOC_VERSION)
    if(DEFINED ENV{SOC_VERSION})
        set(SOC_VERSION $ENV{SOC_VERSION})
    else()
        set(SOC_VERSION Ascend910B4)
    endif()
endif()

set(package_name atanh)

# 1. 加载 CANN 内置的算子构建模块
find_package(ASC REQUIRED
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 2. 设置构建产物形态为 .run 算子安装包
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 3. Host 侧：解析算子原型注册代码，生成 aclnn 调用代码与原型/tiling 库
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/op_host ops_srcs)

npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

# 3.1 算子原型库（图模式接入）
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${ops_srcs}
    ${proto_src}
)

# 3.2 单算子 API（aclnn）调用库
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# 3.3 Tiling 库
npu_op_library(cust_optiling TILING
    ${ops_srcs}
)

# 4. Kernel 侧：编译 Ascend C 核函数
npu_op_kernel_options(ascendc_kernels ALL OPTIONS -O3)

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE atanh
    KERNEL_DIR ./
    COMPUTE_UNIT ${SOC_VERSION}
    KERNEL_FILE atanh.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 5. 将 Host 侧与 Kernel 侧产物加入算子包
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
        ascendc_kernels
)

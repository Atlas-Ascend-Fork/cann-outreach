# =============================================================================
# add_custom —— Ascend C 自定义算子工程顶层构建配置
#
# 工程产物为可安装的 OPP 包（custom_opp_*.run），部署后可通过
# aclnnAddCustomGetWorkspaceSize / aclnnAddCustom 接口调用。
# npu_op_* 系列 CMake 函数由 CANN 开发套件提供的算子工程构建扩展注入。
# =============================================================================
cmake_minimum_required(VERSION 3.14)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------- CANN 环境定位 ----------------------------
if(DEFINED ASCEND_CANN_PACKAGE_PATH AND NOT "${ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
    set(CANN_PATH "${ASCEND_CANN_PACKAGE_PATH}")
elseif(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(CANN_PATH "$ENV{ASCEND_HOME_PATH}")
else()
    set(CANN_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH "${CANN_PATH}")

if(NOT EXISTS "${CANN_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    message(FATAL_ERROR
        "未找到 CANN Ascend C 编译框架，请检查 ASCEND_CANN_PACKAGE_PATH / ASCEND_HOME_PATH：${CANN_PATH}")
endif()
include("${CANN_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")

# ---------------------------- 工程参数 ----------------------------
# 自定义算子 vendor 名称，决定安装包名与部署目录 vendors/customize。
set(package_name "customize")
# 自动生成代码（aclnn API、op_proto 等）的输出目录。
set(ASCEND_AUTOGEN_PATH "${CMAKE_BINARY_DIR}/autogen")
file(MAKE_DIRECTORY "${ASCEND_AUTOGEN_PATH}")

# ---------------------------- 子目录 ----------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# ---------------------------- 打包 ----------------------------
npu_op_package(${package_name}
    TYPE RUN
    CONFIG INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

npu_op_package_add(${package_name}
    LIBRARY
        ascendc_kernels
        cust_optiling
        cust_opapi
        cust_op_proto
)

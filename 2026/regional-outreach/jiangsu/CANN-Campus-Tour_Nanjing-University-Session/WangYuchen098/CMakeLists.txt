# ============================================================================
# AddCustom 算子工程 - 顶层构建配置
# ----------------------------------------------------------------------------
# 构建产物：
#   build/cust_opmaster_rt2.0.so   Tiling 库        （op_host）
#   build/libcust_opsproto_rt2.0.so 算子原型库      （op_host）
#   build/op_kernel/ascendc_kernels/binary/<soc>/*.o  Kernel 二进制（op_kernel）
#   build/custom_opp_<platform>.run  可安装的算子包
#
# 依赖 CANN 工具链提供的 Ascend C 构建宏（find_package(ASC)）：
#   npu_op_package / npu_op_code_gen / npu_op_library / npu_op_kernel_*
# 用法见 build.sh，直接调 cmake 时需自行指定 -DASCEND_COMPUTE_UNIT=<soc>。
# ============================================================================

cmake_minimum_required(VERSION 3.16.0)

# ACLNN / Ascend C 头文件依赖 C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project(add_custom_op_prj)

# Ascend C 编译规则（提供 ASC 语言与 npu_op_* 宏）
find_package(ASC REQUIRED)

# 目标 SOC，可通过 -DASCEND_COMPUTE_UNIT=ascend910b 覆盖
if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT "ascend910b")
endif()

# 算子包名：vendor 目录与产物文件名均基于此
set(package_name add_custom)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
    add_subdirectory(op_host)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
    add_subdirectory(op_kernel)
endif()

message(STATUS "==============================================================")
message(STATUS " AddCustom operator project")
message(STATUS "   package_name       : ${package_name}")
message(STATUS "   ASCEND_COMPUTE_UNIT: ${ASCEND_COMPUTE_UNIT}")
message(STATUS "   ASCEND_HOME_PATH   : $ENV{ASCEND_HOME_PATH}")
message(STATUS "==============================================================")
message(WARNING "cmake 'make' does NOT build kernel binary by default. Use: bash build.sh --soc=<soc>")

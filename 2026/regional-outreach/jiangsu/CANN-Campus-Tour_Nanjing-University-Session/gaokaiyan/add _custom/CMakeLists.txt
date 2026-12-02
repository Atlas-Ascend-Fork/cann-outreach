# =============================================================================
# add_custom 算子 —— 顶层 CMake 构建配置
#
# 说明：
#  - 真正的构建入口是 build.sh（负责检测 CANN 环境、注入 ASCEND_HOME_PATH、
#    配置并编译、打包 opp）。
#  - 本文件仅做工程级配置并向下分发：
#      op_host/  -> Host 侧（InferShape / InferDataType / Tiling + 注册）-> libadd_custom.so
#      op_kernel/ -> Kernel 侧（Ascend C）-> add_custom_kernel.o
#  - 依赖 CANN（Ascend C 工具链）；请通过 build.sh 传入 -DASCEND_HOME_PATH。
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# CANN 根目录：优先取 -DASCEND_HOME_PATH 传入值，其次取环境变量
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH AND DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
if(NOT DEFINED ASCEND_HOME_PATH AND DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME_PATH $ENV{ASCEND_TOOLKIT_HOME})
endif()

if(NOT ASCEND_HOME_PATH)
    message(WARNING
        "未设置 ASCEND_HOME_PATH：请通过 build.sh 构建，或手动传入 -DASCEND_HOME_PATH=<CANN 根目录>。")
endif()

message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------------------------------------------------------------------------
# 子目录构建
# ---------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

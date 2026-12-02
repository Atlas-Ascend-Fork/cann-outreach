# =============================================================================
# add_custom 算子工程顶层 CMake 配置
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES C CXX)

# ---- CANN 环境检查 --------------------------------------------------------
if (DEFINED ENV{CANN_PACKAGE_PATH})
    set(CANN_PACKAGE_PATH $ENV{CANN_PACKAGE_PATH})
elseif (DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(CANN_PACKAGE_PATH $ENV{ASCEND_TOOLKIT_HOME})
else()
    message(FATAL_ERROR "未设置 CANN_PACKAGE_PATH 或 ASCEND_TOOLKIT_HOME，请先 source set_env.sh")
endif()

# 引入 CANN 提供的 CMake 模块
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${CANN_PACKAGE_PATH}/tools/cmake)
find_package(ascend REQUIRED)

# ---- 目标 SoC -------------------------------------------------------------
# 由 build.sh 通过 -DASCEND_SOC_NAME=xxx 传入；缺省时使用默认值
if (NOT DEFINED ASCEND_SOC_NAME OR ASCEND_SOC_NAME STREQUAL "")
    set(ASCEND_SOC_NAME "Ascend910B1")
endif()
message(STATUS "Target SoC: ${ASCEND_SOC_NAME}")

# ---- 编译选项 -------------------------------------------------------------
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-fPIC)

# ---- 子工程 ---------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

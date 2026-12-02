# =============================================================================
# add_custom 自定义算子 —— 根 CMake 构建配置
#
# 职责：
#   1. 定位 CANN 工具链路径（优先环境变量 ASCEND_HOME_PATH，其次默认安装路径）
#   2. 添加 op_host 子工程，构建 Host 侧 .so
#   3. 注册 add_custom 算子的构建目标，供 build.sh 统一调用
#
# 说明：
#   - 本工程面向 CANN 8.x（Ascend C）自定义算子开发框架。
#   - Kernel 侧 .o 由 CANN 编译器在 build.sh 中生成，CMake 负责 Host 侧构建。
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# ---------------------------------------------------------------------------
# CANN 工具链路径：优先环境变量 ASCEND_HOME_PATH，其次默认安装路径
# ---------------------------------------------------------------------------
if(NOT DEFINED CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

message(STATUS "[add_custom] CANN_PACKAGE_PATH = ${CANN_PACKAGE_PATH}")
if(NOT EXISTS "${CANN_PACKAGE_PATH}")
    message(WARNING "[add_custom] 工具链路径不存在: ${CANN_PACKAGE_PATH}")
endif()

# ---------------------------------------------------------------------------
# 输出目录统一放在工程根下的 output/
# ---------------------------------------------------------------------------
set(ADD_CUSTOM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(ADD_CUSTOM_OUTPUT_DIR "${ADD_CUSTOM_ROOT}/output")
file(MAKE_DIRECTORY "${ADD_CUSTOM_OUTPUT_DIR}")

# ---------------------------------------------------------------------------
# Host 侧子工程
# ---------------------------------------------------------------------------
add_subdirectory(op_host)

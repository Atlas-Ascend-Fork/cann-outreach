# =============================================================================
# gcd123 算子 —— 顶层构建配置
#
# 由 build.sh 调用。配置 CANN 工具链，并构建 op_host / op_kernel 两个子目录。
# =============================================================================
cmake_minimum_required(VERSION 3.10)
project(gcd123 LANGUAGES C CXX)

# ------------------------- 构建选项 -------------------------
set(SOC_VERSION "ascend910b" CACHE STRING "Ascend SoC version (e.g. ascend910b, ascend310b3)")
set(CANN_PKG_ROOT "$ENV{CANN_PATH}" CACHE PATH "CANN package root")
if(NOT CANN_PKG_ROOT)
    set(CANN_PKG_ROOT "$ENV{ASCEND_HOME_PATH}")
endif()
if(NOT CANN_PKG_ROOT)
    message(FATAL_ERROR
        "未找到 CANN 路径。请通过 -DCANN_PKG_ROOT=<path> 传入，"
        "或先执行 source <CANN>/ascend-toolkit/set_env.sh 设置 CANN_PATH / ASCEND_HOME_PATH。")
endif()

message(STATUS "SOC_VERSION   = ${SOC_VERSION}")
message(STATUS "CANN_PKG_ROOT = ${CANN_PKG_ROOT}")

# ------------------------- CANN 工具链 -------------------------
set(ASCEND_TOOLKIT_PATH "${CANN_PKG_ROOT}/ascend-toolkit")

include_directories(
    "${ASCEND_TOOLKIT_PATH}/include"
    "${ASCEND_TOOLKIT_PATH}/include/operator"
    "${ASCEND_TOOLKIT_PATH}/include/operator/tiling"
    "${ASCEND_TOOLKIT_PATH}/include/acl"
)
link_directories("${ASCEND_TOOLKIT_PATH}/lib64")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 统一产物输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# ------------------------- 子目录 -------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

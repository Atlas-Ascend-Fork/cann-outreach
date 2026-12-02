# ============================================================================
# Gcd123 AscendC 自定义算子 - 顶层构建配置
#
# 依赖：CANN（ascend-toolkit），环境要求见 README.md
# 构建：./build.sh（或手动执行 cmake + make）
# 产物：output/
#   - lib/libcust_opapi.so    Host tiling 动态库
#   - ops/gcd123.tilingdef    Tiling 配置
#   - kernel/gcd123_kernel.o  AICore kernel 目标文件
# ============================================================================
cmake_minimum_required(VERSION 3.14)
project(gcd123 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------- CANN 工具链路径 ----------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# 默认产物安装目录
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
    set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/output)
endif()

add_subdirectory(op_host)
add_subdirectory(op_kernel)

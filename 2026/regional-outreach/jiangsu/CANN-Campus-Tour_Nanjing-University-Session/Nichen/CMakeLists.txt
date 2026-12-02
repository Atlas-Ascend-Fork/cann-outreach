# ============================================================================
# add_custom 算子构建（CMake）
# ⚠️ 模板：具体的 target / include 路径 / 汇编器调用随 CANN 版本变化，
#    请以本机 CANN 的 AscendC 自定义算子 sample 的 CMakeLists 为准调整。
# ============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES CXX)

set(ASCENDC_HOME "${ASCEND_HOME}/ascendc" CACHE PATH "AscendC 安装目录")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设备侧 kernel（编译为 AI Core 可执行文件）
add_library(add_custom_kernel OBJECT
    add_custom.cpp
)
target_include_directories(add_custom_kernel PRIVATE
    ${ASCENDC_HOME}/include
)

# 主机侧 tiling（编译为 tiling 库）
add_library(add_custom_tiling OBJECT
    add_custom_tiling.cpp
)
target_include_directories(add_custom_tiling PRIVATE
    ${ASCENDC_HOME}/include
    ${ASCEND_HOME}/tools/tiling   # 以本机 CANN 为准
)

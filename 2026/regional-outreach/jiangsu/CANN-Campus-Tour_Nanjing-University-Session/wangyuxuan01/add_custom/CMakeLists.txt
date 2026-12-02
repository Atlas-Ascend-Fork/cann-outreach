# ==============================================================================
# add_custom 算子构建配置
# 说明：本工程通过 build.sh 调用，SOC_VERSION 由 build.sh 传入。
# ==============================================================================
cmake_minimum_required(VERSION 3.5.1)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-std=c++14)

if (NOT SOC_VERSION)
    set(SOC_VERSION "Ascend910B1")
endif()

# CANN Toolkit 安装路径，按实际环境修改（例如 /usr/local/Ascend/ascend-toolkit/latest）
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")

# 头文件搜索路径
include_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# Host 侧源码（算子原型注册 + tiling 实现）
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(add_custom SHARED ${OP_HOST_SRC})

target_link_libraries(add_custom PRIVATE
    ascendcl
    graph
    register
    tiling
    base
)

# Kernel 侧 (op_kernel/*.cpp) 由 CANN 算子编译器在算子执行前的
# 编译流程中自动编译（或通过 aoe/aoc 工具离线编译），无需在此重复编译。

# 安装产物到 build_out
install(TARGETS add_custom
        LIBRARY DESTINATION .
        ARCHIVE DESTINATION .)

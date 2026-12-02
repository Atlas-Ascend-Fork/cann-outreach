cmake_minimum_required(VERSION 3.16)
project(atanh_ascendc CXX)

# ============================================================
# atanh 算子 CMake 构建配置
# 使用方式：先执行 build.sh（其会准备环境变量并调用本文件）
# ============================================================

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径（由 build.sh 中的环境变量提供）
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
        CACHE PATH "Path to CANN toolkit installation")
endif()

set(ATANH_HOST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(ATANH_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

# ------------------------------------------------------------
# Host 侧：算子形状推导 / Tiling 注册库
# 编译产物：libatanh_host.so
# ------------------------------------------------------------
file(GLOB ATANH_HOST_SRC ${ATANH_HOST_DIR}/*.cpp)

add_library(atanh_host SHARED ${ATANH_HOST_SRC})

target_include_directories(atanh_host PRIVATE
    ${ATANH_HOST_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
    ${ASCEND_CANN_PACKAGE_PATH}/include/register
)

target_compile_definitions(atanh_host PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
)

# ------------------------------------------------------------
# 安装：把 Host 侧 so 拷到输出目录
# Kernel 侧 atanh.cpp 由 CANN 工具链（如 ascendc 编译脚本）单独编译，
# 此处仅做文件归集，便于后续打包。
# ------------------------------------------------------------
install(TARGETS atanh_host
        LIBRARY DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/build_out
)
install(FILES ${ATANH_KERNEL_DIR}/atanh.cpp
        DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/build_out
)

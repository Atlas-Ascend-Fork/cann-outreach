# ============================================================
# op_host 子工程：独立构建 Host 侧库 libadd_custom_host
#
#   独立构建（在本目录下执行）：
#     mkdir -p build && cd build
#     cmake -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest ..
#     make
#
#   顶层聚合构建时本文件由 add_subdirectory(../op_host) 引入。
# ============================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 若独立构建，则在此处解析 CANN 路径；顶层构建时由父工程预先设置
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

add_library(add_custom_host STATIC add_custom.cpp)

target_include_directories(add_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# 宿主侧复用 Kernel 侧的 Tiling 结构定义（add_custom_tiling.h 同目录）
target_compile_options(add_custom_host PRIVATE -fPIC)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(add_custom_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

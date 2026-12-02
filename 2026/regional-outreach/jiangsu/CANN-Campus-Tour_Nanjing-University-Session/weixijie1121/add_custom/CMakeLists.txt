# add_custom 算子构建配置
# 通过 build.sh 调用：
#   bash build.sh [ASCEND_CANN_PACKAGE_PATH] [SOC_VERSION]
cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_BUILD_TYPE "Release")

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN 开发包安装路径")
endif ()

if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b" CACHE STRING "目标芯片型号")
endif ()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "SOC_VERSION              = ${SOC_VERSION}")

# ---------- Host 侧：算子原型注册 + tiling，编译为动态库 ----------
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(add_custom_host SHARED ${OP_HOST_SRC})
target_include_directories(add_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_libraries(add_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libgraph.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libregister.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libtiling_api.so
)
target_compile_options(add_custom_host PRIVATE -fPIC -O2)

# ---------- Kernel 侧：使用 CANN 提供的 ASCEND CMake 语言编译算子二进制 ----------
# 要求 CANN >= 7.0（其 toolchain 中内置 ASCEND 语言与 add_kernel 支持）
enable_language(ASCEND)

file(GLOB OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_kernel(add_custom_kernel ${SOC_VERSION} ${OP_KERNEL_SRC})

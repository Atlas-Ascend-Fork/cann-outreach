cmake_minimum_required(VERSION 3.16.0)
project(gcd123)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE STRING "CANN 软件包路径")
endif()

file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# ---------------------------------------------------------------------------
# Kernel 侧：AscendC kernel 编译。
# ascendc_library / ascendc_compile_ir 接口由 CANN 自定义算子样例工程的
# cmake/modules.cmake 提供；推荐直接使用 msopgen 基于本目录 gcd123.json
# 生成完整工程，并将 op_host / op_kernel 源码拷贝到生成工程中编译（见 README）。
# ---------------------------------------------------------------------------
list(APPEND CMAKE_MODULE_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/cmake")
include(modules) # 提供 ascendc_library

ascendc_library(gcd123_kernel SHARED ${KERNEL_SRC})

# Host 侧：InferShape / Tiling 注册
add_library(gcd123_host SHARED ${HOST_SRC})
target_include_directories(gcd123_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
    ${ASCEND_CANN_PACKAGE_PATH}/include/register
    ${ASCEND_CANN_PACKAGE_PATH}/runtime
)
target_link_libraries(gcd123_host PRIVATE
    graph
    register
    tiling
    c_sec
    gcd123_kernel
)
target_compile_definitions(gcd123_host PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

cmake_minimum_required(VERSION 3.16.0)
project(relu_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径，可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 或环境变量覆盖
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
if(NOT EXISTS ${ASCEND_CANN_PACKAGE_PATH})
    message(FATAL_ERROR "CANN package not found at ${ASCEND_CANN_PACKAGE_PATH}, please install CANN toolkit first.")
endif()

# 是否启用 CPU 调试模式：cmake -DUSE_CPU_DEBUG=ON ..
option(USE_CPU_DEBUG "Enable AscendC CPU debug mode" OFF)
if(USE_CPU_DEBUG)
    add_definitions(-DASCENDC_CPU_DEBUG)
endif()

add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
add_compile_options(-std=c++17 -Wno-deprecated-declarations)

# 引入 CANN 提供的 cmake 扩展（含 add_ascendc_library）
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${ASCEND_CANN_PACKAGE_PATH}/tools/cmake)
include(cmake/ascendc.cmake)

# 编译自定义算子为动态库
add_ascendc_library(relu_custom SHARED
    op_kernel/relu_custom.cpp
    op_host/relu_custom.cpp
)

target_include_directories(relu_custom PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

cmake_minimum_required(VERSION 3.12)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN Toolkit 安装路径，可通过 -DCANN_ROOT=xxx 覆盖
if(NOT CANN_ROOT)
    set(CANN_ROOT /usr/local/Ascend/ascend-toolkit/latest)
endif()

list(APPEND CMAKE_MODULE_PATH ${CANN_ROOT}/compiler/cmake)

# 引入 Ascend C kernel 编译模块
find_package(Kernel REQUIRED)

# 1) 编译 device 侧 kernel（vec 类型算子）
add_kernel(add_custom "vec" op_kernel/add_custom.cpp)
add_kernel_dependencies(add_custom)

# 2) 编译 host 侧算子库（shape/tiling 注册）
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(add_custom_host SHARED ${OP_HOST_SRC})
target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_ROOT}/include
)
target_link_libraries(add_custom_host PRIVATE
    tiling_api
    register
    ascend_protobuf
)

# 安装：build_out/ 下生成算子包目录结构
install(TARGETS add_custom_host
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/op_impl/ai_core/tbe)

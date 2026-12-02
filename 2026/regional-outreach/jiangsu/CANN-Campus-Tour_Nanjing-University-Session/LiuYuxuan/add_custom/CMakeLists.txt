# CMakeLists.txt — add_custom 自定义算子构建配置
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 软件包路径
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend" CACHE PATH "CANN 软件包路径")
endif()

# 头文件搜索路径
include_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# Host 侧源文件
file(GLOB_RECURSE OP_HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# Kernel 侧源文件
file(GLOB_RECURSE OP_KERNEL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_library(add_custom SHARED ${OP_HOST_SOURCES} ${OP_KERNEL_SOURCES})
target_compile_definitions(add_custom PRIVATE
    ASCENDC_CPU_DEBUG=0
)

set_target_properties(add_custom PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# 输出目录
set(OUTPUT_DIR ${CMAKE_SOURCE_DIR}/build_out)
file(MAKE_DIRECTORY ${OUTPUT_DIR})

install(TARGETS add_custom
        LIBRARY DESTINATION ${OUTPUT_DIR}
)

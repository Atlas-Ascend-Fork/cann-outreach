cmake_minimum_required(VERSION 3.12)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN package path")
endif()

# CANN 编译工具链由 Ascend CANN 提供，此处按标准自定义算子工程组织源码
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

message(STATUS "CANN package: ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "Host sources: ${OP_HOST_SRC}")
message(STATUS "Kernel sources: ${OP_KERNEL_SRC}")

# 自定义算子编译：使用 CANN 提供的 cmake 模块生成算子安装包
execute_process(
    COMMAND bash -c "ls ${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake"
    RESULT_VARIABLE _cmake_dir_check
)
if(NOT _cmake_dir_check EQUAL 0)
    message(FATAL_ERROR "CANN package not found at ${ASCEND_CANN_PACKAGE_PATH}, please set ASCEND_CANN_PACKAGE_PATH")
endif()

list(APPEND CMAKE_MODULE_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake)
include(cmake/ascend)

add_modules("add_custom" ${OP_HOST_SRC} ${OP_KERNEL_SRC})

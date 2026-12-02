# Relu 算子 CMake 构建配置
cmake_minimum_required(VERSION 3.16)
project(Relu)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

# Host 侧编译选项
set(HOST_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(KERNEL_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

# 使用 CANN 提供的算子构建宏 (op_host + op_kernel 一起构建为 custom op)
if(EXISTS ${ASCEND_HOME_PATH}/tools/cmake/cmakes/custom_op_build.cmake)
    include(${ASCEND_HOME_PATH}/tools/cmake/cmakes/custom_op_build.cmake)
    add_kernel(Relu_op SHARED
        ${HOST_SOURCE_DIR}/relu.cpp
        ${KERNEL_SOURCE_DIR}/relu.cpp
    )
    target_include_directories(Relu_op PRIVATE
        ${HOST_SOURCE_DIR}
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/include/graph
        ${ASCEND_HOME_PATH}/include/ge
        ${ASCEND_HOME_PATH}/include/tiling
    )
else()
    # 兜底: 只构建 Host 侧动态库
    aux_source_directory(${HOST_SOURCE_DIR} HOST_SRCS)
    add_library(relu_host SHARED ${HOST_SRCS})
    target_include_directories(relu_host PRIVATE
        ${HOST_SOURCE_DIR}
        ${ASCEND_HOME_PATH}/include
        ${ASCEND_HOME_PATH}/include/graph
        ${ASCEND_HOME_PATH}/include/ge
        ${ASCEND_HOME_PATH}/include/tiling
    )
endif()
